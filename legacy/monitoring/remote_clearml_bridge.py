#!/usr/bin/env python3
"""Real-time, disconnect-proof TAMU ACES 4x H100 -> Local PC & ClearML Mirror Bridge.

Streams remote TAMU ACES Slurm runs back to the local workstation in real time so
they behave identically to a local training run:
  1. Uses a persistent SSH ControlMaster socket (~80ms per poll, zero handshake spam).
  2. Every --poll-secs (default 15s), pulls newly appended bytes from:
       - <remote-run-dir>/metrics.jsonl           -> <local-log-dir>/metrics.jsonl (fsynced)
       - <remote-run-dir>/cluster_telemetry.jsonl -> <local-log-dir>/cluster_telemetry.jsonl
                                                     AND injected into metrics.jsonl for ClearML!
       - <remote-run-dir>/slurm.<job_id>.{out,err}-> <local-log-dir>/slurm.<job_id>.{out,err}
       - <remote-run-dir>/job_meta.json           -> <local-log-dir>/job_meta.json
  3. Queries live Slurm squeue status (state, node, elapsed, time_left) and local ACES
     SSH certificate expiry TTL, augmenting every cluster_gpu_stats event so ClearML
     tracks 4x H100 per-GPU util/power/temp/clocks/VRAM/throttle, host CPU/RAM/NVMe,
     Slurm runtime/SU burn, and SSH cert countdown in real time.
  4. Periodically scans <remote-run-dir>/ckpts for completed .safetensors / *_state.json /
     manifest.json files (ignoring *.tmp/*.part), pulls updated files atomically via
     multiplexed scp, verifies remote SHA-256 == local SHA-256 (retrying cleanly if the
     remote checkpoint was mid-write), writes .sha256 receipts, archives rolling full
     milestone snapshots under <local-ckpt-dir>/milestones/, and emits `checkpoint_synced`
     events into metrics.jsonl / ClearML.
  5. Supervises `hydra3_clearml.py tail --no-local-gpu` with full lineage, tags,
     hypothesis, and auto-restart on child exit using persistent clearml_state.json.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_REPO_DIR = Path(os.environ.get("HYDRA3_REPO_DIR", str(Path(__file__).resolve().parents[2])))
CLEARML_PYTHON = Path(os.environ.get("HYDRA3_CLEARML_PYTHON", sys.executable))
CLEARML_SCRIPT = Path(__file__).resolve().parent / "hydra3_clearml.py"
CLEARML_CONF = Path(
    os.environ.get(
        "CLEARML_CONFIG_FILE",
        str(Path.home() / "tmp" / "clearml-server" / "client.conf"),
    )
)
DEFAULT_LOCAL_ROOT = DEFAULT_REPO_DIR / "v7.1" / "runs" / "remote_mirror"
DEFAULT_REMOTE_RUN_DIR = os.environ.get("HYDRA3_REMOTE_RUN_DIR", "")
MARKER_BEGIN = "__ACES_BRIDGE_JSON_BEGIN__"
MARKER_END = "__ACES_BRIDGE_JSON_END__"
MAX_READ_BYTES = 1 << 20  # 1 MiB per poll slice

_STOP = False


def _on_signal(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [aces-bridge] {msg}", flush=True)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_fsync(path: Path, data: bytes) -> None:
    if not data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def _ssh_opts(ctrl_path: str) -> list[str]:
    return [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ControlMaster=auto",
        "-o",
        f"ControlPath={ctrl_path}",
        "-o",
        "ControlPersist=180",
    ]


def _ssh_run(
    host: str,
    ctrl_path: str,
    remote_cmd: str,
    *,
    timeout: int = 45,
    stdin_text: str | None = None,
) -> str:
    cmd = ["ssh", *_ssh_opts(ctrl_path), host, remote_cmd]
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-320:]
        raise RuntimeError(f"ssh rc={proc.returncode}: {err}")
    return proc.stdout


def _parse_marked_json(stdout: str) -> dict[str, Any]:
    i0 = stdout.find(MARKER_BEGIN)
    i1 = stdout.find(MARKER_END)
    if i0 < 0 or i1 < 0 or i1 <= i0:
        raise RuntimeError(f"Missing JSON markers in remote output: {stdout[-240:]!r}")
    data = json.loads(stdout[i0 + len(MARKER_BEGIN) : i1].strip())
    if not isinstance(data, dict):
        raise TypeError("Parsed remote JSON is not an object")
    return data


def _parse_slurm_time_s(s: str) -> float | None:
    """Parse Slurm D-HH:MM:SS / HH:MM:SS / MM:SS into seconds."""
    s = (s or "").strip()
    if not s or s in ("N/A", "INVALID", "UNLIMITED", "NOT_SET"):
        return None
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        try:
            days = int(d_part)
        except ValueError:
            return None
    parts = s.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        return float(days * 86400 + nums[0] * 3600 + nums[1] * 60 + nums[2])
    if len(nums) == 2:
        return float(days * 86400 + nums[0] * 60 + nums[1])
    if len(nums) == 1:
        return float(days * 86400 + nums[0])
    return None


def _ssh_cert_hours_left(cert_glob: str | None = None) -> float | None:
    """Check remaining hours on TAMU ACES OpenSSH certificate if present."""
    candidates: list[Path] = []
    if cert_glob:
        candidates.append(Path(cert_glob).expanduser())
    ssh_dir = Path.home() / ".ssh"
    if ssh_dir.exists():
        for p in sorted(ssh_dir.glob("*-cert.pub")):
            if p not in candidates:
                candidates.append(p)
    now = time.time()
    best_h: float | None = None
    for cp in candidates:
        if not cp.exists():
            continue
        p = subprocess.run(
            ["ssh-keygen", "-L", "-f", str(cp)], capture_output=True, text=True, check=False
        )
        if p.returncode != 0:
            continue
        m = re.search(r"Valid:\s+from\s+\S+\s+to\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", p.stdout)
        if not m:
            continue
        try:
            # OpenSSH ssh-keygen -L prints local wall-clock timestamp.
            exp_dt = datetime.fromisoformat(m.group(1))
            hrs = (exp_dt.timestamp() - now) / 3600.0
            if best_h is None or hrs > best_h:
                best_h = hrs
        except ValueError:
            continue
    return round(best_h, 2) if best_h is not None else None


def _build_remote_poll_py(
    *,
    remote_run_dir: str,
    remote_ckpt_dir: str,
    offsets: dict[str, int],
    job_id: str,
    list_ckpts: bool,
) -> str:
    cfg = json.dumps(
        {
            "run_dir": remote_run_dir,
            "ckpt_dir": remote_ckpt_dir,
            "offsets": offsets,
            "job_id": job_id,
            "list_ckpts": bool(list_ckpts),
            "max_bytes": MAX_READ_BYTES,
        }
    )
    return f"""
import base64, json, os, subprocess
from pathlib import Path

cfg = json.loads({cfg!r})
run_dir = Path(cfg["run_dir"])
res = {{"files": {{}}, "job_meta": None, "slurm": None, "ckpts": None}}

meta_p = run_dir / "job_meta.json"
if meta_p.exists():
    try:
        res["job_meta"] = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        pass

jid = str(cfg.get("job_id") or "")
if not jid and isinstance(res["job_meta"], dict):
    jid = str(res["job_meta"].get("slurm_job_id") or "")

targets = {{
    "metrics.jsonl": run_dir / "metrics.jsonl",
    "cluster_telemetry.jsonl": run_dir / "cluster_telemetry.jsonl",
}}
if jid:
    targets[f"slurm.{{jid}}.out"] = run_dir / f"slurm.{{jid}}.out"
    targets[f"slurm.{{jid}}.err"] = run_dir / f"slurm.{{jid}}.err"

max_b = int(cfg["max_bytes"])
for key, fp in targets.items():
    off = int(cfg["offsets"].get(key, 0))
    entry = {{"exists": False, "size": 0, "new_offset": off, "has_more": False, "b64": ""}}
    if fp.exists():
        try:
            st = fp.stat()
            entry["exists"] = True
            entry["size"] = int(st.st_size)
            if st.st_size < off:
                off = 0
            if st.st_size > off:
                with fp.open("rb") as fh:
                    fh.seek(off)
                    data = fh.read(max_b)
                if data:
                    is_jsonl = key.endswith(".jsonl")
                    if is_jsonl and not data.endswith(b"\\n"):
                        last_nl = data.rfind(b"\\n")
                        if last_nl >= 0:
                            data = data[: last_nl + 1]
                        elif off + len(data) < st.st_size and len(data) >= max_b:
                            # Single JSONL record exceeds MAX_READ_BYTES; read through its newline.
                            with fp.open("rb") as fh:
                                fh.seek(off + len(data))
                                rest = fh.readline()
                            data = (data + rest) if rest.endswith(b"\\n") else b""
                        else:
                            # Hold partial trailing line until writer terminates it with newline.
                            data = b""
                    elif not is_jsonl and len(data) >= max_b and not data.endswith(b"\\n"):
                        last_nl = data.rfind(b"\\n")
                        if last_nl >= 0:
                            data = data[: last_nl + 1]
                    if data:
                        entry["b64"] = base64.b64encode(data).decode("ascii")
                        entry["new_offset"] = off + len(data)
                        entry["has_more"] = entry["new_offset"] < st.st_size
                    else:
                        entry["new_offset"] = off
            else:
                entry["new_offset"] = off
        except OSError:
            pass
    res["files"][key] = entry

try:
    sq_cmd = ["squeue", "-h", "-o", "%i|%j|%T|%M|%L|%N|%R"]
    if jid:
        sq_cmd += ["-j", jid]
    else:
        sq_cmd += ["-u", os.environ.get("USER", "")]
    p = subprocess.run(
        sq_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=10,
        check=False,
    )
    rows = []
    for ln in (p.stdout or "").strip().splitlines():
        parts = ln.split("|")
        if len(parts) >= 7:
            rows.append({{
                "job_id": parts[0].strip(),
                "name": parts[1].strip(),
                "state": parts[2].strip(),
                "elapsed": parts[3].strip(),
                "time_left": parts[4].strip(),
                "node": parts[5].strip(),
                "reason": parts[6].strip(),
            }})
    res["slurm"] = rows
except Exception:
    res["slurm"] = []

if cfg["list_ckpts"] and cfg["ckpt_dir"]:
    cdir = Path(cfg["ckpt_dir"])
    items = []
    if cdir.exists():
        for root, _dirs, files in os.walk(cdir):
            for fname in sorted(files):
                if fname.endswith((".tmp", ".part", ".lock")):
                    continue
                if not (fname.endswith(".safetensors") or fname.endswith(".json")):
                    continue
                fp = Path(root) / fname
                try:
                    fst = fp.stat()
                except OSError:
                    continue
                rel = str(fp.relative_to(cdir))
                items.append({{"rel": rel, "size": int(fst.st_size), "mtime_ns": int(fst.st_mtime_ns)}})
    res["ckpts"] = items

print({MARKER_BEGIN!r})
print(json.dumps(res, separators=(",", ":")))
print({MARKER_END!r})
"""


def _remote_sha256(host: str, ctrl_path: str, remote_path: str) -> str:
    py = (
        f"import hashlib\n"
        f"h = hashlib.sha256()\n"
        f"with open({remote_path!r}, 'rb') as f:\n"
        f"    for b in iter(lambda: f.read(4 << 20), b''):\n"
        f"        h.update(b)\n"
        f"print({MARKER_BEGIN!r} + h.hexdigest() + {MARKER_END!r})\n"
    )
    out = _ssh_run(host, ctrl_path, "python3 -", timeout=60, stdin_text=py)
    i0 = out.find(MARKER_BEGIN)
    i1 = out.find(MARKER_END)
    if i0 < 0 or i1 < 0:
        raise RuntimeError(f"Failed to read remote sha256 for {remote_path}")
    return out[i0 + len(MARKER_BEGIN) : i1].strip()


def _sync_single_ckpt(
    *,
    host: str,
    ctrl_path: str,
    remote_ckpt_dir: str,
    rel_path: str,
    local_ckpt_dir: Path,
) -> tuple[Path, str, int]:
    remote_full = f"{remote_ckpt_dir.rstrip('/')}/{rel_path}"
    dst = local_ckpt_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")

    # Retry once if remote checkpoint rotated mid-copy.
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            r_sha_before = _remote_sha256(host, ctrl_path, remote_full)
            subprocess.run(
                ["scp", "-q", *_ssh_opts(ctrl_path), f"{host}:{remote_full}", str(tmp)],
                check=True,
                timeout=300,
            )
            l_sha = _sha256_file(tmp)
            if l_sha != r_sha_before:
                r_sha_after = _remote_sha256(host, ctrl_path, remote_full)
                if l_sha != r_sha_after:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {rel_path}: local={l_sha[:12]} remote={r_sha_after[:12]}"
                    )
            size = tmp.stat().st_size
            tmp.replace(dst)
            dst.with_name(dst.name + ".sha256").write_text(
                f"{l_sha}  {dst.name}\n", encoding="utf-8"
            )
            return dst, l_sha, size
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            last_err = exc
            with contextlib.suppress(OSError):
                tmp.unlink()
            if attempt == 0:
                time.sleep(2.0)
    raise RuntimeError(f"Failed syncing {rel_path}: {last_err}")


def _maybe_archive_milestone(
    local_ckpt_dir: Path,
    latest_path: Path,
    latest_sha: str,
    cur_step: int,
    state: dict[str, Any],
    milestone_every_steps: int,
) -> Path | None:
    if milestone_every_steps <= 0 or cur_step <= 0 or not latest_path.exists():
        return None
    last_ms = int(state.get("last_milestone_step") or 0)
    if cur_step - last_ms < milestone_every_steps:
        return None
    ms_dir = local_ckpt_dir / "milestones"
    ms_dir.mkdir(parents=True, exist_ok=True)
    dst = ms_dir / f"step_{cur_step:07d}_full.safetensors"
    if not dst.exists():
        tmp = dst.with_name(dst.name + ".part")
        shutil.copy2(latest_path, tmp)
        tmp.replace(dst)
        dst.with_name(dst.name + ".sha256").write_text(
            f"{latest_sha}  {dst.name}\n", encoding="utf-8"
        )
    state["last_milestone_step"] = cur_step
    return dst


def _start_clearml_child(
    args: argparse.Namespace, local_log: Path, state_json: Path
) -> subprocess.Popen[bytes]:
    env = {**os.environ, "CLEARML_CONFIG_FILE": str(CLEARML_CONF)}
    cmd = [
        str(CLEARML_PYTHON),
        str(CLEARML_SCRIPT),
        "tail",
        "--log-path",
        str(local_log),
        "--state-path",
        str(state_json),
        "--project",
        args.project,
        "--task-name",
        args.task_name,
        "--mode",
        args.mode,
        "--repo-dir",
        str(args.repo_dir),
        "--entry-point",
        args.entry_point,
        "--no-local-gpu",
    ]
    if args.tags:
        cmd += ["--tags", args.tags]
    if args.parent_task_id:
        cmd += ["--parent-task-id", args.parent_task_id]
    if args.hypothesis:
        cmd += ["--hypothesis", args.hypothesis]
    return subprocess.Popen(cmd, env=env)


def _extract_latest_step(raw_bytes: bytes, cur_step: int, mode: str = "bc") -> int:
    key = "generation" if mode == "ppo" else "opt_step"
    for ln in raw_bytes.decode("utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            continue
        st = d.get(key)
        if isinstance(st, int) and st > cur_step:
            cur_step = st
    return cur_step


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Real-time ACES 4x H100 -> Local PC & ClearML Mirror Bridge"
    )
    ap.add_argument("--host", default="aces")
    ap.add_argument("--remote-run-dir", default=DEFAULT_REMOTE_RUN_DIR)
    ap.add_argument("--remote-ckpt-dir", default="")
    ap.add_argument(
        "--job-id",
        default="",
        help="Optional Slurm Job ID (auto-detected from job_meta.json if omitted)",
    )
    ap.add_argument("--local-log-dir", default=str(DEFAULT_LOCAL_ROOT / "logs"))
    ap.add_argument("--local-ckpt-dir", default=str(DEFAULT_LOCAL_ROOT / "ckpts"))
    ap.add_argument("--repo-dir", default=str(DEFAULT_REPO_DIR))
    ap.add_argument("--project", default="Hydra3/v7.1-BC")
    ap.add_argument("--task-name", default="v7.1.1-stage1-bc-wsd-aces-4xh100")
    ap.add_argument("--parent-task-id", default="")
    ap.add_argument("--tags", default="v7.1.1,stage1-bc,bf16_sr,aces,4xh100,sm_90a,houou-only")
    ap.add_argument(
        "--hypothesis",
        default=(
            "Hydra3 v7.1.1 clean Step-0 Stage-1A WSD BC on TAMU ACES 4x H100 sm_90a "
            "(BF16_SR + FP32 5-bucket overlapped NCCL AllReduce, w_b3=0, detach_critic_enc, "
            "critic_subsample_kyoku, grp_lambda_mc=0, decoupled WD 0.04/0.08 + norm_wd 0.01)"
        ),
    )
    ap.add_argument("--mode", default="bc")
    ap.add_argument("--entry-point", default="v7.1/infra/aces/stage1a_bc_aces_ddp.slurm")
    ap.add_argument("--poll-secs", type=float, default=15.0)
    ap.add_argument("--ckpt-check-every", type=int, default=4)
    ap.add_argument("--milestone-every-steps", type=int, default=25000)
    ap.add_argument(
        "--su-rate-per-gpu-hr", type=float, default=20.0, help="Estimated ACES SU/GPU-hr for H100"
    )
    a = ap.parse_args()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    remote_run_dir = a.remote_run_dir.rstrip("/")
    if not remote_run_dir:
        ap.error("--remote-run-dir (or HYDRA3_REMOTE_RUN_DIR) is required")
    remote_ckpt_dir = (a.remote_ckpt_dir or f"{remote_run_dir}/ckpts").rstrip("/")

    local_log_dir = Path(a.local_log_dir)
    local_ckpt_dir = Path(a.local_ckpt_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    local_metrics = local_log_dir / "metrics.jsonl"
    local_telem = local_log_dir / "cluster_telemetry.jsonl"
    clearml_state = local_log_dir / "clearml_state.json"
    sync_state_path = local_log_dir / "aces_sync_state.json"
    ctrl_dir = Path(
        os.environ.get("HYDRA3_SSH_MUX_DIR", str(Path.home() / "tmp" / "hydra3_ssh_mux"))
    )
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    ctrl_path = str(ctrl_dir / f"mux_{os.getpid()}_%r_%h_%p")

    state: dict[str, Any] = {
        "offsets": {},
        "synced_ckpts": {},
        "total_bytes_mirrored": 0,
        "total_ckpts_mirrored": 0,
        "current_opt_step": 0,
        "last_milestone_step": 0,
        "job_id": a.job_id,
        "start_epoch": time.time(),
    }
    if sync_state_path.exists():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            loaded = json.loads(sync_state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
    if a.job_id:
        state["job_id"] = a.job_id

    child = _start_clearml_child(a, local_metrics, clearml_state)
    _log(
        f"Started ACES 4x H100 mirror: {a.host}:{remote_run_dir} -> {local_log_dir} "
        f"(ClearML project={a.project} task={a.task_name})"
    )

    poll_idx = 0
    backoff_s = 5.0
    cert_warned = False

    try:
        while not _STOP:
            poll_idx += 1
            do_ckpts = (poll_idx % max(1, a.ckpt_check_every)) == 0
            try:
                # Drain multi-MiB log backlogs cleanly before sleeping.
                while not _STOP:
                    py_body = _build_remote_poll_py(
                        remote_run_dir=remote_run_dir,
                        remote_ckpt_dir=remote_ckpt_dir,
                        offsets=state.setdefault("offsets", {}),
                        job_id=str(state.get("job_id") or ""),
                        list_ckpts=do_ckpts,
                    )
                    out = _ssh_run(a.host, ctrl_path, "python3 -", timeout=45, stdin_text=py_body)
                    res = _parse_marked_json(out)
                    do_ckpts = False  # Only check checkpoints once per poll cycle.

                    meta = res.get("job_meta")
                    if isinstance(meta, dict):
                        _atomic_write_json(local_log_dir / "job_meta.json", meta)
                        if meta.get("slurm_job_id"):
                            state["job_id"] = str(meta["slurm_job_id"])

                    slurm_rows = res.get("slurm") or []
                    cur_job = slurm_rows[0] if slurm_rows else None
                    slurm_running = (
                        1 if (cur_job and cur_job.get("state") in ("RUNNING", "COMPLETING")) else 0
                    )
                    slurm_rem_s = (
                        _parse_slurm_time_s(cur_job.get("time_left", "")) if cur_job else None
                    )
                    slurm_el_s = (
                        _parse_slurm_time_s(cur_job.get("elapsed", "")) if cur_job else None
                    )
                    cert_hrs = _ssh_cert_hours_left()
                    if cert_hrs is not None and cert_hrs < 6.0 and not cert_warned:
                        _log(
                            f"WARNING: ACES SSH certificate expires in {cert_hrs:.2f} hours! Renew soon."
                        )
                        cert_warned = True

                    state["last_slurm"] = cur_job
                    state["ssh_cert_hours_left"] = cert_hrs
                    state["last_poll_ts"] = time.time()

                    files = res.get("files") or {}
                    any_more = False
                    # 1. Mirror hydra3 metrics.jsonl directly.
                    m_info = files.get("metrics.jsonl") or {}
                    if m_info.get("b64"):
                        raw = base64.b64decode(m_info["b64"])
                        _append_fsync(local_metrics, raw)
                        state["offsets"]["metrics.jsonl"] = int(m_info["new_offset"])
                        state["total_bytes_mirrored"] = int(
                            state.get("total_bytes_mirrored", 0)
                        ) + len(raw)
                        state["current_opt_step"] = _extract_latest_step(
                            raw, int(state.get("current_opt_step", 0)), a.mode
                        )
                        any_more = any_more or bool(m_info.get("has_more"))

                    # 2. Mirror cluster_telemetry.jsonl AND inject enriched records into metrics.jsonl.
                    t_info = files.get("cluster_telemetry.jsonl") or {}
                    if t_info.get("b64"):
                        raw_t = base64.b64decode(t_info["b64"])
                        _append_fsync(local_telem, raw_t)
                        state["offsets"]["cluster_telemetry.jsonl"] = int(t_info["new_offset"])
                        state["total_bytes_mirrored"] = int(
                            state.get("total_bytes_mirrored", 0)
                        ) + len(raw_t)
                        enriched_lines: list[bytes] = []
                        ngpus_meta = int((meta or {}).get("ngpus", 4) or 4)
                        for ln in raw_t.decode("utf-8", errors="replace").splitlines():
                            ln = ln.strip()
                            if not ln.startswith("{"):
                                continue
                            try:
                                rec = json.loads(ln)
                            except json.JSONDecodeError:
                                continue
                            rec["opt_step"] = int(state.get("current_opt_step", 0))
                            rec["slurm_running"] = slurm_running
                            if slurm_rem_s is not None:
                                rec["slurm_remaining_h"] = round(slurm_rem_s / 3600.0, 4)
                            if slurm_el_s is not None:
                                rec["slurm_elapsed_h"] = round(slurm_el_s / 3600.0, 4)
                                rec["est_su_burned"] = round(
                                    (slurm_el_s / 3600.0) * ngpus_meta * a.su_rate_per_gpu_hr, 2
                                )
                            if cert_hrs is not None:
                                rec["ssh_cert_hours_left"] = cert_hrs
                            enriched_lines.append(
                                (json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
                            )
                        if enriched_lines:
                            _append_fsync(local_metrics, b"".join(enriched_lines))
                        any_more = any_more or bool(t_info.get("has_more"))

                    # 3. Mirror Slurm stdout/stderr logs locally.
                    for key, finfo in files.items():
                        if key in ("metrics.jsonl", "cluster_telemetry.jsonl"):
                            continue
                        if finfo.get("b64"):
                            raw_s = base64.b64decode(finfo["b64"])
                            _append_fsync(local_log_dir / key, raw_s)
                            state["offsets"][key] = int(finfo["new_offset"])
                            any_more = any_more or bool(finfo.get("has_more"))

                    # 4. Mirror checkpoints with remote-vs-local SHA-256 verification.
                    ckpts = res.get("ckpts")
                    if isinstance(ckpts, list):
                        synced = state.setdefault("synced_ckpts", {})
                        for it in ckpts:
                            if _STOP:
                                break
                            rel = str(it["rel"])
                            sz = int(it["size"])
                            mt = int(it["mtime_ns"])
                            prev = synced.get(rel)
                            if (
                                isinstance(prev, dict)
                                and prev.get("size") == sz
                                and prev.get("mtime_ns") == mt
                            ):
                                continue
                            _log(f"Mirroring checkpoint {rel} ({sz / (1 << 20):.2f} MiB)...")
                            dst, sha, dl_sz = _sync_single_ckpt(
                                host=a.host,
                                ctrl_path=ctrl_path,
                                remote_ckpt_dir=remote_ckpt_dir,
                                rel_path=rel,
                                local_ckpt_dir=local_ckpt_dir,
                            )
                            synced[rel] = {
                                "size": dl_sz,
                                "mtime_ns": mt,
                                "sha256": sha,
                                "local_path": str(dst),
                                "synced_ts": time.time(),
                            }
                            state["total_ckpts_mirrored"] = (
                                int(state.get("total_ckpts_mirrored", 0)) + 1
                            )
                            _log(f"Verified checkpoint {rel} sha256={sha[:16]} -> {dst}")

                            ev = {
                                "event": "checkpoint_synced",
                                "ts_unix": round(time.time(), 2),
                                "source": "aces_to_local",
                                "rel_path": rel,
                                "local_path": str(dst),
                                "size_mib": round(dl_sz / (1 << 20), 2),
                                "sha256": sha,
                            }
                            _append_fsync(
                                local_metrics,
                                (json.dumps(ev, separators=(",", ":")) + "\n").encode("utf-8"),
                            )

                            if rel == "latest.safetensors":
                                ms = _maybe_archive_milestone(
                                    local_ckpt_dir,
                                    dst,
                                    sha,
                                    int(state.get("current_opt_step", 0)),
                                    state,
                                    a.milestone_every_steps,
                                )
                                if ms is not None:
                                    _log(f"Archived full milestone snapshot -> {ms}")

                    _atomic_write_json(sync_state_path, state)
                    backoff_s = 5.0
                    if not any_more:
                        break
            except (
                OSError,
                subprocess.SubprocessError,
                RuntimeError,
                ValueError,
                TypeError,
            ) as exc:
                _log(f"Transient sync error (retry in {backoff_s:.0f}s): {exc}")
                for _ in range(int(backoff_s * 2)):
                    if _STOP:
                        break
                    time.sleep(0.5)
                backoff_s = min(30.0, backoff_s * 1.5)
                continue

            if child.poll() is not None:
                _log(f"ClearML tailer exited (rc={child.returncode}); restarting...")
                child = _start_clearml_child(a, local_metrics, clearml_state)

            for _ in range(int(max(1.0, a.poll_secs) * 2)):
                if _STOP:
                    break
                time.sleep(0.5)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["ssh", "-O", "exit", "-o", f"ControlPath={ctrl_path}", a.host],
                check=False,
                capture_output=True,
                timeout=5,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
