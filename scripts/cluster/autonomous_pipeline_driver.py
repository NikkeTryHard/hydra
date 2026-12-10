#!/usr/bin/env python3
"""Self-contained multi-day autonomous ACES 4x H100 pipeline driver for Hydra3 v7.1.

Designed to run unattended across chained 48-hour Slurm jobs (--dependency=afterany)
even after interactive SSH certificates expire. Enforces:
  1. Distributed atomic active-job lock + graceful handoff protocol (including safe
     checkpoint-boundary takeover from legacy session jobs like 2498123).
  2. Immutable SHA-256-verified binary copied to node-local NVMe ($TMPDIR).
  3. Atomic NVMe unpack of tenhou-2026.tar with sentinel.
  4. In-cluster audit_v71.py RED circuit breaker (halts cleanly on RED, preventing
     chained jobs from burning SUs on a broken run) + crash-loop guard.
  5. Full resumable state machine:
       stage2_rl -> stage2_post_eval (SWA/best selection) ->
       phase5a_vrpo -> phase5b_hbr_psro -> phase5c_oorasu_ab -> completed
  6. Clean SIGTERM handling (#SBATCH --signal=B:TERM@300): forwards SIGTERM to
     hydra3 ppo so the current generation commits companions + latest.safetensors
     atomically, emits ppo_done, releases the active lock, and hands off seamlessly.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
MONITORING_DIR = REPO_ROOT / "scripts" / "monitoring"
if str(MONITORING_DIR) not in sys.path:
    sys.path.insert(0, str(MONITORING_DIR))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [auto-pipeline] {msg}", flush=True)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Instant zero-copy hardlink for immutable snapshots with cross-FS atomic copy fallback."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    try:
        tmp.unlink(missing_ok=True)
        os.link(src, tmp)
        os.replace(tmp, dst)
        return
    except OSError:
        pass
    finally:
        # POSIX rename(2) is a no-op if tmp and dst already refer to the same inode.
        tmp.unlink(missing_ok=True)
    _atomic_copy(src, dst)


def seed_league_dir_fast(src_dir: Path, dst_dir: Path) -> None:
    """Seed a new stage's league dir instantaneously via hardlinks for immutable *.safetensors
    snapshots while making independent copies of mutable metadata (*.json)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src_dir.iterdir()):
        if not entry.is_file() or entry.name == ".seeded":
            continue
        target = dst_dir / entry.name
        if target.exists():
            continue
        if entry.suffix == ".safetensors":
            _link_or_copy(entry, target)
        else:
            _atomic_copy(entry, target)
    (dst_dir / ".seeded").write_text("ok\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_meta(path: Path) -> dict[str, str]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"truncated safetensors: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    meta = hdr.get("__metadata__", {}) or {}
    return {str(k): str(v) for k, v in meta.items()}


def read_ckpt_updates(path: Path) -> int:
    if not path.exists():
        return 0
    return int(read_safetensors_meta(path).get("updates", "0"))


def verify_checkpoint_and_companions(ckpt_path: Path) -> tuple[bool, int, str]:
    """Verify latest.safetensors is readable and matches EMA/priv companions."""
    if not ckpt_path.exists():
        return False, 0, "missing"
    try:
        main_u = read_ckpt_updates(ckpt_path)
    except (OSError, ValueError, struct.error, json.JSONDecodeError) as exc:
        return False, 0, f"unreadable main: {exc}"
    stem = ckpt_path.with_suffix("")
    for suffix in (".ema.safetensors", ".priv.safetensors", ".priv_ema.safetensors"):
        comp = Path(str(stem) + suffix)
        if comp.exists():
            try:
                cu = read_ckpt_updates(comp)
            except (OSError, ValueError, struct.error, json.JSONDecodeError) as exc:
                return False, main_u, f"unreadable {comp.name}: {exc}"
            if main_u > 0 and cu != main_u:
                return False, main_u, f"companion mismatch {comp.name}: {cu} != {main_u}"
    return True, main_u, "ok"


def copy_ckpt_with_companions(src: Path, dst: Path) -> None:
    """Copy a checkpoint and all companion files atomically (companions first, main last)."""
    src_stem = src.with_suffix("")
    dst_stem = dst.with_suffix("")
    for suffix in (
        ".ema.safetensors",
        ".priv.safetensors",
        ".priv_ema.safetensors",
        ".vrpo_q.safetensors",
        ".rl_state.json",
    ):
        s_comp = Path(str(src_stem) + suffix)
        if s_comp.exists():
            _atomic_copy(s_comp, Path(str(dst_stem) + suffix))
    _atomic_copy(src, dst)


def slurm_job_is_active(job_id: str) -> bool:
    if not job_id or not job_id.isdigit():
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%T"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        state = proc.stdout.strip().upper()
        return state in {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "STAGE_OUT"}
    return False


def slurm_has_pending_successor(job_name: str, self_job_id: str) -> bool:
    user = os.environ.get("USER", "")
    if not user:
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["squeue", "-h", "-u", user, "-n", job_name, "-o", "%i %T"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        for ln in proc.stdout.splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[0] != self_job_id and parts[1].upper() == "PENDING":
                return True
    return False


def tail_last_ppo_gen(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    try:
        with metrics_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 131072))
            chunk = fh.read()
        for ln in reversed(chunk.splitlines()):
            ln = ln.strip()
            if not ln.startswith(b"{"):
                continue
            with contextlib.suppress(ValueError, UnicodeDecodeError):
                rec = json.loads(ln.decode("utf-8"))
                if rec.get("event") == "ppo_gen":
                    return rec
    except OSError:
        return None
    return None


def wait_for_legacy_safe_boundary(
    legacy_job_id: str,
    stage2_dir: Path,
    timeout_secs: float = 900.0,
    poll_secs: float = 5.0,
) -> bool:
    """Wait until a legacy job (e.g. 2498123) hits a clean saved_ckpt commit boundary."""
    metrics_p = stage2_dir / "metrics.jsonl"
    latest_p = stage2_dir / "ckpts" / "latest.safetensors"
    t0 = time.time()
    init_u = read_ckpt_updates(latest_p) if latest_p.exists() else 0
    _log(
        f"Legacy job {legacy_job_id} active on {stage2_dir}; waiting for clean saved_ckpt "
        f"boundary (current updates={init_u}, timeout={timeout_secs:.0f}s)..."
    )
    while time.time() - t0 < timeout_secs:
        if not slurm_job_is_active(legacy_job_id):
            _log(f"Legacy job {legacy_job_id} already exited.")
            return True
        last = tail_last_ppo_gen(metrics_p)
        if last and bool(last.get("saved_ckpt")):
            gen = int(last.get("generation", 0))
            ok, u, reason = verify_checkpoint_and_companions(latest_p)
            age_s = time.time() - latest_p.stat().st_mtime if latest_p.exists() else 0.0
            if ok and u >= gen and age_s >= 2.0:
                _log(
                    f"Legacy job {legacy_job_id} reached clean saved_ckpt boundary "
                    f"(gen={gen}, updates={u}, age={age_s:.1f}s); cancelling legacy job cleanly."
                )
                subprocess.run(["scancel", legacy_job_id], check=False, timeout=15)
                for _ in range(30):
                    if not slurm_job_is_active(legacy_job_id):
                        return True
                    time.sleep(2.0)
                return not slurm_job_is_active(legacy_job_id)
            _log(f"Waiting for commit settle: ok={ok} u={u} gen={gen} age={age_s:.1f}s ({reason})")
        time.sleep(poll_secs)
    return False


H2H_PT10_NEUTRAL = -11.25  # Exact 50/50 Tenhou 10d baseline: (90 + 45 + 0 - 180) / 4


def h2h_pt10_edge(ev: dict[str, Any]) -> float:
    """Head-to-head Tenhou 10d point gain above the 50/50 equal-strength baseline (-11.25)."""
    return float(ev.get("delta_pt_10d", -999.0)) - H2H_PT10_NEUTRAL


def h2h_promotes(ev: dict[str, Any], min_edge: float = 0.5, max_rank: float = 2.505) -> bool:
    """True when candidate beats reference in direct H2H by >= min_edge 10d-pt without rank loss."""
    return h2h_pt10_edge(ev) > min_edge and float(ev.get("mean_rank", 9.9)) <= max_rank


class ActiveJobLock:
    """Distributed Slurm-aware lock with graceful handoff support."""

    def __init__(self, pipeline_root: Path, stage2_dir: Path, job_id: str) -> None:
        self.pipeline_root = pipeline_root
        self.stage2_dir = stage2_dir
        self.job_id = job_id
        self.lock_path = pipeline_root / ".active_job.lock"
        self.handoff_path = pipeline_root / ".handoff_request.json"
        self._acquired = False

    def acquire(
        self,
        *,
        auto_takeover_legacy: bool = True,
        handoff_timeout_secs: float = 900.0,
    ) -> None:
        self.pipeline_root.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + handoff_timeout_secs
        while True:
            if self.lock_path.exists():
                info: dict[str, Any] = {}
                with contextlib.suppress(OSError, ValueError):
                    info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                holder = str(info.get("job_id", ""))
                if holder == self.job_id:
                    self._acquired = True
                    return
                if holder and slurm_job_is_active(holder):
                    _atomic_write_json(
                        self.handoff_path,
                        {
                            "requested_by": self.job_id,
                            "target_job_id": holder,
                            "ts_unix": round(time.time(), 2),
                        },
                    )
                    _log(
                        f"Requested graceful handoff from active autonomous job {holder}; "
                        f"waiting for lock release..."
                    )
                    if time.time() >= deadline:
                        raise TimeoutError(f"Timed out waiting for active job {holder} handoff")
                    time.sleep(10.0)
                    continue
                _log(f"Clearing stale active lock from inactive job '{holder}'.")
                with contextlib.suppress(OSError):
                    self.lock_path.unlink(missing_ok=True)

            # Check if a legacy session job (without .active_job.lock) is still driving stage2_dir.
            legacy_meta = self.stage2_dir / "job_meta.json"
            if legacy_meta.exists():
                legacy_jid = ""
                with contextlib.suppress(OSError, ValueError):
                    lm = json.loads(legacy_meta.read_text(encoding="utf-8"))
                    legacy_jid = str(lm.get("slurm_job_id", ""))
                if legacy_jid and legacy_jid != self.job_id and slurm_job_is_active(legacy_jid):
                    if not auto_takeover_legacy:
                        raise RuntimeError(
                            f"Legacy job {legacy_jid} still active and AUTO_TAKEOVER_LEGACY=0"
                        )
                    ok = wait_for_legacy_safe_boundary(
                        legacy_jid, self.stage2_dir, timeout_secs=handoff_timeout_secs
                    )
                    if not ok:
                        raise TimeoutError(f"Legacy job {legacy_jid} did not exit cleanly")

            # Atomic create via O_CREAT | O_EXCL so two starting jobs never race.
            payload = (
                json.dumps(
                    {
                        "job_id": self.job_id,
                        "host": os.uname().nodename,
                        "pid": os.getpid(),
                        "started_ts": round(time.time(), 2),
                    },
                    indent=2,
                )
                + "\n"
            )
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                self._acquired = True
                self.handoff_path.unlink(missing_ok=True)
                _log(
                    f"Acquired active pipeline lock for job {self.job_id} on {os.uname().nodename}."
                )
                return
            except FileExistsError:
                time.sleep(2.0)

    def handoff_requested_by_other(self) -> str | None:
        if not self.handoff_path.exists():
            return None
        req: dict[str, Any] | None = None
        with contextlib.suppress(OSError, ValueError):
            req = json.loads(self.handoff_path.read_text(encoding="utf-8"))
        if not isinstance(req, dict):
            return None
        req_by = str(req.get("requested_by", ""))
        if (
            req_by
            and req_by != self.job_id
            and (not req_by.isdigit() or slurm_job_is_active(req_by))
        ):
            return req_by
        return None

    def release(self) -> None:
        if not self._acquired:
            return
        with contextlib.suppress(OSError, ValueError):
            if self.lock_path.exists():
                info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if str(info.get("job_id", "")) == self.job_id:
                    self.lock_path.unlink(missing_ok=True)
        self._acquired = False


class TelemetrySampler:
    """Appends cluster_gpu_stats JSONL compatible with aces_clearml_bridge.py."""

    def __init__(
        self,
        out_path: Path,
        pid_path: Path,
        work_dir: Path,
        job_id: str,
        interval_s: float = 15.0,
    ) -> None:
        self.out_path = out_path
        self.pid_path = pid_path
        self.work_dir = work_dir
        self.job_id = job_id
        self.interval_s = max(5.0, interval_s)
        self.start_ts = time.time()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @staticmethod
    def _f(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    def _run(self) -> None:
        host = os.uname().nodename
        query = (
            "index,utilization.gpu,utilization.memory,memory.used,memory.total,"
            "power.draw,power.limit,temperature.gpu,clocks.current.sm,clocks.current.memory,"
            "pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active"
        )
        while not self._stop.is_set():
            now = time.time()
            pid = None
            pid_alive = 0
            with contextlib.suppress(OSError, ValueError):
                pid = int(self.pid_path.read_text(encoding="utf-8").strip())
                os.kill(pid, 0)
                pid_alive = 1
            gpus: list[dict[str, Any]] = []
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                p = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                for ln in p.stdout.strip().splitlines():
                    parts = [c.strip() for c in ln.split(",")]
                    if len(parts) < 13:
                        continue
                    th_raw = parts[12]
                    try:
                        th_bits = int(th_raw, 16) if th_raw.startswith("0x") else int(th_raw)
                    except ValueError:
                        th_bits = 0
                    gpus.append(
                        {
                            "index": int(parts[0]),
                            "idx": int(parts[0]),
                            "util_pct": self._f(parts[1]),
                            "mem_util_pct": self._f(parts[2]),
                            "mem_used_mib": self._f(parts[3]),
                            "mem_total_mib": self._f(parts[4]),
                            "power_w": self._f(parts[5]),
                            "power_limit_w": self._f(parts[6]),
                            "temp_c": self._f(parts[7]),
                            "sm_clk_mhz": self._f(parts[8]),
                            "mem_clk_mhz": self._f(parts[9]),
                            "pcie_gen": self._f(parts[10]),
                            "pcie_width": self._f(parts[11]),
                            "throttle_bits": th_bits,
                            "throttle_hex": hex(th_bits),
                        }
                    )
            utils = [g["util_pct"] for g in gpus if g["util_pct"] is not None]
            pwrs = [g["power_w"] for g in gpus if g["power_w"] is not None]
            temps = [g["temp_c"] for g in gpus if g["temp_c"] is not None]
            clks = [g["sm_clk_mhz"] for g in gpus if g["sm_clk_mhz"] is not None]
            vrams = [g["mem_used_mib"] for g in gpus if g["mem_used_mib"] is not None]
            pwr_cap_n = sum(1 for g in gpus if (g["throttle_bits"] & 0x04) != 0)
            therm_n = sum(1 for g in gpus if (g["throttle_bits"] & 0x68) != 0)
            th_any = 1 if any((g["throttle_bits"] & ~0x03) != 0 for g in gpus) else 0
            rec = {
                "event": "cluster_gpu_stats",
                "ts_unix": round(now, 2),
                "slurm_job_id": self.job_id,
                "hostname": host,
                "elapsed_s": round(max(0.0, now - self.start_ts), 1),
                "slurm_elapsed_h": round(max(0.0, now - self.start_ts) / 3600.0, 4),
                "pid": pid,
                "pid_alive": pid_alive,
                "slurm_running": 1,
                "num_gpus": len(gpus),
                "gpus": gpus,
                "mean_util_pct": round(sum(utils) / len(utils), 2) if utils else None,
                "min_util_pct": round(min(utils), 2) if utils else None,
                "mean_power_w": round(sum(pwrs) / len(pwrs), 2) if pwrs else None,
                "total_power_w": round(sum(pwrs) / 1.0, 2) if pwrs else None,
                "max_temp_c": round(max(temps), 1) if temps else None,
                "mean_sm_clk_mhz": round(sum(clks) / len(clks), 1) if clks else None,
                "max_vram_mib": round(max(vrams), 1) if vrams else None,
                "throttle_any": th_any,
                "pwr_cap_throttle_gpus": pwr_cap_n,
                "therm_throttle_gpus": therm_n,
            }
            with contextlib.suppress(OSError):
                self.out_path.parent.mkdir(parents=True, exist_ok=True)
                with self.out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    fh.flush()
            self._stop.wait(self.interval_s)


def run_audit_check(metrics_path: Path) -> tuple[str, list[str], list[str]]:
    """Run in-cluster audit_v71.evaluate_log and return (verdict, red, yellow)."""
    if not metrics_path.exists() or metrics_path.stat().st_size == 0:
        return "HEALTHY", [], []
    import audit_v71

    res = audit_v71.evaluate_log(str(metrics_path), check_liveness=False)
    verdict = str(res.get("verdict", "HEALTHY"))
    red = [str(x) for x in res.get("red", [])]
    yellow = [str(x) for x in res.get("yellow", [])]
    return verdict, red, yellow


def stage_nvme_assets(
    hydra_bin_src: Path,
    expected_sha256: str,
    val2026_tar: Path,
    work_dir: Path,
    *,
    dry_run: bool = False,
) -> tuple[Path, Path]:
    """Verify immutable binary SHA-256, copy to NVMe, and atomically unpack tenhou-2026."""
    if not hydra_bin_src.exists():
        raise FileNotFoundError(f"Hydra3 binary missing: {hydra_bin_src}")
    actual_sha = sha256_file(hydra_bin_src)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"Binary SHA-256 mismatch for {hydra_bin_src}: "
            f"actual={actual_sha} != expected={expected_sha256}"
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    local_bin = work_dir / "hydra3"
    if not dry_run:
        if not local_bin.exists() or sha256_file(local_bin) != actual_sha:
            _atomic_copy(hydra_bin_src, local_bin)
            local_bin.chmod(0o755)
    else:
        local_bin = hydra_bin_src

    data_dir = work_dir / "data"
    ready_sentinel = data_dir / ".tenhou_2026.ready"
    houou_dir = data_dir / "tenhou-houou-2026"
    if (
        not dry_run
        and val2026_tar.exists()
        and not (ready_sentinel.exists() and houou_dir.is_dir())
    ):
        tmp_unpack = work_dir / f".unpack_{os.getpid()}"
        if tmp_unpack.exists():
            shutil.rmtree(tmp_unpack)
        tmp_unpack.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(val2026_tar), "-C", str(tmp_unpack)], check=True)
        extracted = tmp_unpack / "tenhou-houou-2026"
        if not extracted.is_dir():
            raise RuntimeError(f"Expected tenhou-houou-2026 inside {val2026_tar}")
        data_dir.mkdir(parents=True, exist_ok=True)
        if houou_dir.exists():
            shutil.rmtree(houou_dir)
        os.replace(extracted, houou_dir)
        shutil.rmtree(tmp_unpack, ignore_errors=True)
        ready_sentinel.write_text(f"ok {time.time():.0f}\n", encoding="utf-8")
    # hydra3_bc index_mjai_dataset requires >= 1 non-val training directory + 1 unique
    # 00a9 file even when building a val-only manifest (PPO only reads the val partition).
    if not dry_run and houou_dir.is_dir():
        other_dirs = [p for p in data_dir.iterdir() if p.is_dir() and p.name != "tenhou-houou-2026"]
        if not other_dirs:
            dummy_dir = data_dir / "tenhou-houou-dummy"
            dummy_dir.mkdir(parents=True, exist_ok=True)
            dummy_link = dummy_dir / "2017010100gm-00a9-0000-00000000.mjai.json.zst"
            if not dummy_link.exists():
                first_zst = next(houou_dir.glob("*.mjai.json.zst"), None)
                if first_zst is not None:
                    os.symlink(first_zst, dummy_link)
    return local_bin, data_dir


def default_plan(root: Path, hydra_bin: Path, binary_sha256: str = "") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "root": str(root),
        "hydra_bin": str(hydra_bin),
        "binary_sha256": binary_sha256,
        "tables_dir": str(root / "assets" / "mahcu_assets"),
        "grp_path": str(root / "assets" / "grp_v71.bin"),
        "val2026_tar": str(root / "data_tars" / "tenhou-2026.tar"),
        "ngpus": 4,
        "slurm_script": str(
            root / "repos" / "hydra3" / "scripts" / "cluster" / "autonomous_pipeline_4g.slurm"
        ),
        "slurm_job_name": "h3_auto_4g",
        "auto_chain_sbatch": True,
        "stage2": {
            "run_dir": str(root / "runs" / "stage2_rl_v711_r2"),
            "total_gens": 1000,
            "games": 4096,
            "minibatch": 1024,
            "grad_accum": 8,
            "precision": "tf32",
            "phase_a_gens": 60,
            "phase_b_gens": 200,
            "lambda_p1": 3.0,
            "lambda_p2": 8.0,
            "lambda_p3": 8.0,
            "lambda_lg_p3": 8.0,
            "critic_lr": "4.0e-5",
            "critic_min_lr": "2.0e-5",
            "critic_steps": 72,
            "critic_replay_gens": 5,
            "critic_wd": "0.03",
            "w_hl21": "0.15",
            "seed": 42,
            "audit_check_interval_s": 300,
            "eval_blocks_final": 4096,
        },
        "phase5a": {
            "enabled": True,
            "run_dir": str(root / "runs" / "phase5a_vrpo_v711"),
            "gens": 150,
            "games": 4096,
            "minibatch": 1024,
            "grad_accum": 8,
            "vrpo_rank": 32,
            "vrpo_warmup_gens": 15,
            "vrpo_blend_max": 0.50,
            "vrpo_lr": "3.0e-4",
            "vrpo_steps": 48,
            "eval_blocks": 4096,
            "seed": 50042,
        },
        "phase5b": {
            "enabled": True,
            "work_dir": str(root / "runs" / "phase5b_psro_v711"),
            "cycles": 2,
            "gens_per_role": 25,
            "hardening_gens": 80,
            "eval_blocks_role": 256,
            "eval_blocks_final": 4096,
            "seed": 55001,
        },
        "phase5c": {
            "enabled": True,
            "eval_blocks": 4096,
            "oorasu_tau": 0.05,
            "seed": 59001,
        },
    }


class AutonomousPipelineDriver:
    def __init__(
        self,
        plan_path: Path,
        pipeline_root: Path,
        work_dir: Path,
        job_id: str,
        *,
        dry_run: bool = False,
        auto_takeover_legacy: bool = True,
    ) -> None:
        self.plan_path = plan_path
        self.pipeline_root = pipeline_root
        self.work_dir = work_dir
        self.job_id = job_id
        self.dry_run = dry_run
        self.auto_takeover_legacy = auto_takeover_legacy
        self.state_path = pipeline_root / "pipeline_state.json"
        self.red_halt_path = pipeline_root / "PIPELINE_HALTED_RED.json"
        self.crash_halt_path = pipeline_root / "PIPELINE_HALTED_CRASHLOOP.json"
        self.plan: dict[str, Any] = json.loads(plan_path.read_text(encoding="utf-8"))
        self.state: dict[str, Any] = self._load_state()
        self.stop_requested = False
        self.stop_reason = ""
        self._active_proc: subprocess.Popen[Any] | None = None
        self.lock = ActiveJobLock(pipeline_root, Path(self.plan["stage2"]["run_dir"]), job_id)

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "stage": "stage2_rl",
            "consecutive_no_progress_restarts": 0,
            "stage2_best_ckpt": "",
            "phase5_base_ckpt": "",
            "phase5a_best_ckpt": "",
            "phase5b_cycles_done": 0,
            "phase5b_best_ckpt": "",
            "champion_ckpt": "",
            "history": [],
        }

    def _save_state(self) -> None:
        self.state["updated_ts"] = round(time.time(), 2)
        self.state["last_job_id"] = self.job_id
        _atomic_write_json(self.state_path, self.state)

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.stop_requested = True
        self.stop_reason = f"signal:{signum}"
        _log(f"Received signal {signum}; initiating graceful shutdown...")
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
            except OSError:
                pass

    def _halt_red(self, stage: str, metrics_path: Path, red: list[str], yellow: list[str]) -> None:
        payload = {
            "halted": True,
            "reason": "audit_v71_RED",
            "stage": stage,
            "job_id": self.job_id,
            "ts_unix": round(time.time(), 2),
            "metrics_path": str(metrics_path),
            "red_alerts": red,
            "yellow_alerts": yellow,
        }
        _atomic_write_json(self.red_halt_path, payload)
        _log(f"HALTING PIPELINE ON RED ({stage}): {red}")

    def _halt_crashloop(self, stage: str, detail: str) -> None:
        payload = {
            "halted": True,
            "reason": "crash_loop",
            "stage": stage,
            "job_id": self.job_id,
            "ts_unix": round(time.time(), 2),
            "consecutive_no_progress_restarts": self.state["consecutive_no_progress_restarts"],
            "detail": detail,
        }
        _atomic_write_json(self.crash_halt_path, payload)
        _log(f"HALTING PIPELINE ON CRASH-LOOP ({stage}): {detail}")

    def _run_eval_v71(
        self,
        local_bin: Path,
        cand: Path,
        ref: Path,
        blocks: int,
        seed: int,
        extra_args: list[str] | None = None,
        eval_precision: str | None = None,
    ) -> dict[str, Any]:
        prec = eval_precision or str(self.plan.get("eval_precision", "fp32"))
        cmd = [
            str(local_bin),
            "eval",
            "--v71",
            "--candidate",
            str(cand),
            "--reference",
            str(ref),
            "--tables",
            str(self.plan["tables_dir"]),
            "--precision",
            prec,
            "--gpus",
            str(self.plan["ngpus"]),
            "--blocks",
            str(blocks),
            "--cohort",
            "64",
            "--seed",
            str(seed),
        ]
        if extra_args:
            cmd.extend(extra_args)
        _log("EVAL CMD: " + " ".join(cmd))
        if self.dry_run:
            return {"event": "eval_v71", "mean_rank": 2.40, "delta_pt_10d": 10.0, "dry_run": True}
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"eval_v71 failed (rc={proc.returncode}): {proc.stderr[-600:]}")
        for ln in reversed(proc.stdout.splitlines()):
            ln = ln.strip()
            if ln.startswith("{") and '"eval_v71"' in ln:
                return json.loads(ln)
        raise RuntimeError(f"eval_v71 JSON missing from stdout: {proc.stdout[-600:]}")

    def _run_ppo_monitored(
        self,
        stage: str,
        cmd: list[str],
        run_dir: Path,
        latest_ckpt: Path,
        audit_interval_s: float = 300.0,
    ) -> tuple[int, bool, bool]:
        """Run hydra3 ppo with live telemetry, handoff watch, and in-cluster RED breaker.

        Returns (returncode, progressed, halted_red).
        """
        metrics_p = run_dir / "metrics.jsonl"
        pid_p = run_dir / "train.pid"
        start_u = read_ckpt_updates(latest_ckpt) if latest_ckpt.exists() else 0

        # Pre-flight RED audit check before launching.
        verdict, red, yellow = run_audit_check(metrics_p)
        if verdict == "RED":
            self._halt_red(stage, metrics_p, red, yellow)
            return 2, False, True

        _log(f"[{stage}] Launching PPO (start_updates={start_u}): {' '.join(cmd)}")
        if self.dry_run:
            return 0, True, False

        # Write job_meta.json for ClearML bridge continuity.
        _atomic_write_json(
            run_dir / "job_meta.json",
            {
                "stage": stage,
                "slurm_job_id": self.job_id,
                "hostname": os.uname().nodename,
                "ngpus": int(self.plan["ngpus"]),
                "start_ts": int(time.time()),
                "driver": "autonomous_pipeline_driver.py",
            },
        )

        telem = TelemetrySampler(
            run_dir / "cluster_telemetry.jsonl", pid_p, self.work_dir, self.job_id
        )
        telem.start()
        last_audit = time.time()
        halted_red = False
        try:
            with metrics_p.open("a", encoding="utf-8") as mf:
                proc = subprocess.Popen(cmd, stdout=mf, stderr=sys.stderr)
                self._active_proc = proc
                pid_p.write_text(f"{proc.pid}\n", encoding="utf-8")
                while proc.poll() is None:
                    if not self.stop_requested:
                        req_by = self.lock.handoff_requested_by_other()
                        if req_by:
                            _log(f"[{stage}] Handoff requested by job {req_by}; sending SIGTERM.")
                            self.stop_requested = True
                            self.stop_reason = f"handoff:{req_by}"
                            proc.send_signal(signal.SIGTERM)
                    if not self.stop_requested and (time.time() - last_audit >= audit_interval_s):
                        last_audit = time.time()
                        v, r_al, y_al = run_audit_check(metrics_p)
                        if v == "RED":
                            self._halt_red(stage, metrics_p, r_al, y_al)
                            halted_red = True
                            proc.send_signal(signal.SIGTERM)
                    time.sleep(5.0)
                rc = proc.wait()
                self._active_proc = None
        finally:
            telem.stop()

        end_u = read_ckpt_updates(latest_ckpt) if latest_ckpt.exists() else 0
        if not halted_red:
            v, r_al, y_al = run_audit_check(metrics_p)
            if v == "RED":
                self._halt_red(stage, metrics_p, r_al, y_al)
                halted_red = True
        return rc, (end_u > start_u), halted_red

    def _run_stage2(self, local_bin: Path, data_dir: Path) -> bool:
        cfg = self.plan["stage2"]
        run_dir = Path(cfg["run_dir"])
        ckpt_dir = run_dir / "ckpts"
        league_dir = run_dir / "league"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        league_dir.mkdir(parents=True, exist_ok=True)
        latest = ckpt_dir / "latest.safetensors"
        anchor = ckpt_dir / "bc_anchor.safetensors"
        best = ckpt_dir / "best.safetensors"
        total_gens = int(cfg["total_gens"])
        done = read_ckpt_updates(latest)
        if done >= total_gens:
            _log(f"[stage2_rl] Already reached updates={done} >= {total_gens}.")
            self.state["stage"] = "stage2_post_eval"
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()
            return True

        rem = total_gens - done
        in_ckpt = latest if latest.exists() else anchor
        cmd = [
            str(local_bin),
            "ppo",
            "--v71",
            str(in_ckpt),
            str(latest),
            "--gpus",
            str(self.plan["ngpus"]),
            "--anchor-ckpt",
            str(anchor),
            "--best-out",
            str(best),
            "--league-dir",
            str(league_dir),
            "--tables",
            str(self.plan["tables_dir"]),
            "--grp",
            str(self.plan["grp_path"]),
            "--val-bc-dir",
            str(data_dir),
            "--val-bc-dirs",
            "tenhou-houou-2026",
            "--val-bc-manifest",
            str(self.work_dir / "manifest_val2026_stage2.tsv"),
            "--val-bc-every",
            "25",
            "--precision",
            str(cfg["precision"]),
            "--eval-precision",
            str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
            "--optimizer",
            "cautious_adamw",
            "--games",
            str(cfg["games"]),
            "--generations",
            str(rem),
            "--total-generations",
            str(total_gens),
            "--phase-a-gens",
            str(cfg["phase_a_gens"]),
            "--phase-b-gens",
            str(cfg["phase_b_gens"]),
            "--lambda-p1",
            str(cfg["lambda_p1"]),
            "--lambda-p2",
            str(cfg["lambda_p2"]),
            "--lambda-p3",
            str(cfg["lambda_p3"]),
            "--lambda-lg-p3",
            str(cfg["lambda_lg_p3"]),
            "--no-adaptive-entropy",
            "--ent-disc",
            "0.0004",
            "--ent-call",
            "0.0004",
            "--ent-riichi",
            "0.0006",
            "--ent-kan",
            "0.0002",
            "--epochs",
            "1",
            "--minibatch",
            str(cfg["minibatch"]),
            "--grad-accum",
            str(cfg["grad_accum"]),
            "--warmup-steps",
            "100",
            "--critic-warmup",
            "2",
            "--critic-lr",
            str(cfg["critic_lr"]),
            "--critic-min-lr",
            str(cfg["critic_min_lr"]),
            "--critic-wd",
            str(cfg["critic_wd"]),
            "--w-hl21",
            str(cfg["w_hl21"]),
            "--critic-replay-gens",
            str(cfg["critic_replay_gens"]),
            "--critic-steps",
            str(cfg["critic_steps"]),
            "--crn-group",
            "4",
            "--league-frac",
            "0.75",
            "--league-sub-cohorts",
            "4",
            "--grp-refresh-every",
            "0",
            "--snapshot-every",
            "10",
            "--save-every",
            "5",
            "--eval-every",
            "10",
            "--eval-tier1-blocks",
            "256",
            "--eval-tier2-blocks",
            "1024",
            "--eval-tier2-every",
            "50",
            "--eval-cohort-blocks",
            "64",
            "--league-rescan-every",
            "10",
            "--seed",
            str(cfg["seed"]),
            "--telemetry",
        ]
        if cfg.get("lr") is not None:
            cmd.extend(["--lr", str(cfg["lr"])])
        if cfg.get("min_lr") is not None:
            cmd.extend(["--min-lr", str(cfg["min_lr"])])
        if cfg.get("kl_bc") is not None:
            cmd.extend(["--kl-bc", str(cfg["kl_bc"])])
        if not latest.exists():
            cmd.extend(["--reset-opt", "--eval-at-start"])

        rc, progressed, halted_red = self._run_ppo_monitored(
            "stage2_rl",
            cmd,
            run_dir,
            latest,
            audit_interval_s=float(cfg.get("audit_check_interval_s", 300)),
        )
        if halted_red:
            return False
        if self.dry_run or read_ckpt_updates(latest) >= total_gens:
            self.state["stage"] = "stage2_post_eval"
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()
            return True
        if progressed or self.stop_requested:
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()
            return False
        self.state["consecutive_no_progress_restarts"] += 1
        self._save_state()
        if self.state["consecutive_no_progress_restarts"] >= 2:
            self._halt_crashloop("stage2_rl", f"rc={rc} without checkpoint progress")
        return False

    def _run_stage2_post_eval(self, local_bin: Path) -> bool:
        cfg = self.plan["stage2"]
        run_dir = Path(cfg["run_dir"])
        ckpt_dir = run_dir / "ckpts"
        league_dir = run_dir / "league"
        art_dir = self.pipeline_root / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        anchor = ckpt_dir / "bc_anchor.safetensors"
        latest = ckpt_dir / "latest.safetensors"
        best = ckpt_dir / "best.safetensors"

        stage2_final = art_dir / "stage2_final.safetensors"
        if not self.dry_run and latest.exists():
            copy_ckpt_with_companions(latest, stage2_final)
        cand_best = best if best.exists() else stage2_final

        # Build 3-checkpoint SWA soup from latest 3 milestones if available.
        soup_p = art_dir / "stage2_swa3.safetensors"
        ms_files = sorted(league_dir.glob("ms_gen_*.safetensors"))[-3:]
        has_soup = False
        if len(ms_files) >= 3 and not self.dry_run:
            soup_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "make_soup_v71.py"),
                "--inputs",
                *[str(p) for p in ms_files],
                "--out",
                str(soup_p),
                "--no-verify-lineage",
            ]
            proc = subprocess.run(soup_cmd, capture_output=True, text=True, check=False)
            has_soup = proc.returncode == 0 and soup_p.exists()

        blocks = int(cfg.get("eval_blocks_final", 1024))
        ev_prec = cfg.get("eval_precision")
        # Use a single paired seed (92001) across all anchor evals for zero deal-variance,
        # and decide promotion via direct head-to-head so weak-anchor non-transitivity
        # (ADR-030) cannot select an earlier looser checkpoint over a stronger late model.
        ev_best = self._run_eval_v71(
            local_bin, cand_best, anchor, blocks, 92001, eval_precision=ev_prec
        )
        winner = cand_best
        eval_report: dict[str, Any] = {"stage2_best_vs_anchor": ev_best}

        if stage2_final.exists() and stage2_final != cand_best:
            ev_fin = self._run_eval_v71(
                local_bin, stage2_final, anchor, blocks, 92001, eval_precision=ev_prec
            )
            eval_report["stage2_final_vs_anchor"] = ev_fin
            ev_h2h_fin = self._run_eval_v71(
                local_bin, stage2_final, cand_best, blocks, 92101, eval_precision=ev_prec
            )
            eval_report["stage2_final_vs_best_h2h"] = ev_h2h_fin
            if h2h_promotes(ev_h2h_fin, min_edge=0.0):
                winner = stage2_final

        if has_soup:
            ev_soup = self._run_eval_v71(
                local_bin, soup_p, anchor, blocks, 92001, eval_precision=ev_prec
            )
            eval_report["stage2_swa3_vs_anchor"] = ev_soup
            ev_h2h_soup = self._run_eval_v71(
                local_bin, soup_p, winner, blocks, 92102, eval_precision=ev_prec
            )
            eval_report["stage2_swa3_vs_winner_h2h"] = ev_h2h_soup
            if h2h_promotes(ev_h2h_soup, min_edge=0.25):
                winner = soup_p

        base_copy = art_dir / "phase5_base.safetensors"
        if not self.dry_run and winner.exists():
            copy_ckpt_with_companions(winner, base_copy)
        _atomic_write_json(art_dir / "stage2_post_eval.json", eval_report)
        self.state["stage2_best_ckpt"] = str(winner)
        self.state["phase5_base_ckpt"] = str(base_copy if base_copy.exists() else winner)
        self.state["champion_ckpt"] = self.state["phase5_base_ckpt"]
        self.state["stage"] = (
            "phase5a_vrpo" if self.plan["phase5a"]["enabled"] else "phase5b_hbr_psro"
        )
        self._save_state()
        return True

    def _run_phase5a_vrpo(self, local_bin: Path, data_dir: Path) -> bool:
        cfg = self.plan["phase5a"]
        if not cfg.get("enabled", True):
            self.state["stage"] = "phase5b_hbr_psro"
            self._save_state()
            return True
        s2_cfg = self.plan["stage2"]
        s2_dir = Path(s2_cfg["run_dir"])
        anchor = s2_dir / "ckpts" / "bc_anchor.safetensors"
        base_ckpt = Path(self.state["phase5_base_ckpt"])
        run_dir = Path(cfg["run_dir"])
        ckpt_dir = run_dir / "ckpts"
        league_dir = run_dir / "league"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not (league_dir / ".seeded").exists() and (s2_dir / "league").exists() and not self.dry_run:
            seed_league_dir_fast(s2_dir / "league", league_dir)
        latest = ckpt_dir / "latest.safetensors"
        best = ckpt_dir / "best.safetensors"
        base_has_opt = (
            base_ckpt.exists()
            and read_safetensors_meta(base_ckpt).get("has_optimizer", "").lower() == "true"
        )
        reset_opt_on_start = (not latest.exists()) and (not base_has_opt)
        if "phase5a_target_updates" not in self.state:
            base_u = read_ckpt_updates(base_ckpt) if (base_ckpt.exists() and base_has_opt) else 0
            self.state["phase5a_target_updates"] = base_u + int(cfg["gens"])
            self._save_state()
        target_u = int(self.state["phase5a_target_updates"])
        done = (
            read_ckpt_updates(latest)
            if latest.exists()
            else (read_ckpt_updates(base_ckpt) if (base_ckpt.exists() and base_has_opt) else 0)
        )
        if done < target_u:
            rem = target_u - done
            in_ckpt = latest if latest.exists() else base_ckpt
            lam = float(s2_cfg["lambda_p3"])
            lam_lg = float(s2_cfg["lambda_lg_p3"])
            cmd = [
                str(local_bin),
                "ppo",
                "--v71",
                str(in_ckpt),
                str(latest),
                "--gpus",
                str(self.plan["ngpus"]),
                "--anchor-ckpt",
                str(anchor),
                "--eval-ref",
                str(base_ckpt),
                "--best-out",
                str(best),
                "--league-dir",
                str(league_dir),
                "--tables",
                str(self.plan["tables_dir"]),
                "--grp",
                str(self.plan["grp_path"]),
                "--val-bc-dir",
                str(data_dir),
                "--val-bc-dirs",
                "tenhou-houou-2026",
                "--val-bc-manifest",
                str(self.work_dir / "manifest_val2026_phase5a.tsv"),
                "--val-bc-every",
                "25",
                "--precision",
                str(cfg.get("precision", s2_cfg["precision"])),
                "--eval-precision",
                str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
                "--optimizer",
                "cautious_adamw",
                "--games",
                str(cfg["games"]),
                "--generations",
                str(rem),
                "--total-generations",
                str(target_u),
                "--phase-a-gens",
                "1",
                "--phase-b-gens",
                "1",
                "--lambda-p1",
                str(lam),
                "--lambda-p2",
                str(lam),
                "--lambda-p3",
                str(lam),
                "--lambda-lg-p3",
                str(lam_lg),
                "--no-adaptive-entropy",
                "--ent-disc",
                "0.0004",
                "--ent-call",
                "0.0004",
                "--ent-riichi",
                "0.0006",
                "--ent-kan",
                "0.0002",
                "--epochs",
                "1",
                "--minibatch",
                str(cfg["minibatch"]),
                "--grad-accum",
                str(cfg["grad_accum"]),
                "--critic-warmup",
                "2",
                "--critic-lr",
                str(s2_cfg["critic_lr"]),
                "--critic-min-lr",
                str(s2_cfg["critic_min_lr"]),
                "--critic-wd",
                str(s2_cfg["critic_wd"]),
                "--w-hl21",
                str(s2_cfg["w_hl21"]),
                "--critic-replay-gens",
                str(s2_cfg["critic_replay_gens"]),
                "--critic-steps",
                str(s2_cfg["critic_steps"]),
                "--vrpo",
                "--vrpo-rank",
                str(cfg["vrpo_rank"]),
                "--vrpo-warmup-gens",
                str(cfg["vrpo_warmup_gens"]),
                "--vrpo-blend",
                str(cfg["vrpo_blend_max"]),
                "--vrpo-lr",
                str(cfg["vrpo_lr"]),
                "--vrpo-steps",
                str(cfg["vrpo_steps"]),
                "--crn-group",
                "4",
                "--league-frac",
                "0.75",
                "--league-sub-cohorts",
                "4",
                "--grp-refresh-every",
                "0",
                "--snapshot-every",
                "10",
                "--save-every",
                "5",
                "--eval-every",
                "10",
                "--eval-tier1-blocks",
                "256",
                "--eval-tier2-every",
                "50",
                "--eval-tier2-blocks",
                "1024",
                "--eval-cohort-blocks",
                "64",
                "--league-rescan-every",
                "10",
                "--seed",
                str(cfg["seed"]),
                "--run-id",
                "phase5a_vrpo_v711",
                "--telemetry",
            ]
            p5a_lr = cfg.get("lr", "8.0e-6")
            # Non-SWA resumes enter cosine_decay_scalar at prog ~0.88..0.95; keep an active
            # fine-tuning floor (4.0e-6) unless explicitly overridden in plan.
            p5a_min_lr = cfg.get(
                "min_lr",
                "4.0e-6" if base_has_opt else s2_cfg.get("min_lr", "2.0e-6"),
            )
            p5a_kl_bc = cfg.get("kl_bc", s2_cfg.get("kl_bc"))
            if p5a_lr is not None:
                cmd.extend(["--lr", str(p5a_lr)])
            if p5a_min_lr is not None:
                cmd.extend(["--min-lr", str(p5a_min_lr)])
            if p5a_kl_bc is not None:
                cmd.extend(["--kl-bc", str(p5a_kl_bc)])
            if reset_opt_on_start:
                cmd.append("--reset-opt")
            rc, progressed, halted_red = self._run_ppo_monitored(
                "phase5a_vrpo", cmd, run_dir, latest
            )
            if halted_red:
                return False
            if not self.dry_run and read_ckpt_updates(latest) < target_u:
                if progressed or self.stop_requested:
                    self.state["consecutive_no_progress_restarts"] = 0
                    self._save_state()
                    return False
                self.state["consecutive_no_progress_restarts"] += 1
                self._save_state()
                if self.state["consecutive_no_progress_restarts"] >= 2:
                    self._halt_crashloop("phase5a_vrpo", f"rc={rc} no progress")
                return False

        cand = best if best.exists() else latest
        ev_base = self._run_eval_v71(
            local_bin,
            cand,
            base_ckpt,
            int(cfg.get("eval_blocks", 1024)),
            93001,
            eval_precision=cfg.get("eval_precision"),
        )
        _atomic_write_json(self.pipeline_root / "artifacts" / "phase5a_eval.json", ev_base)
        if h2h_promotes(ev_base, min_edge=0.5):
            self.state["phase5a_best_ckpt"] = str(cand)
            self.state["champion_ckpt"] = str(cand)
        else:
            self.state["phase5a_best_ckpt"] = str(base_ckpt)
        self.state["stage"] = "phase5b_hbr_psro"
        self.state["consecutive_no_progress_restarts"] = 0
        self._save_state()
        return True

    def _run_phase5b_hbr_psro(self, local_bin: Path, data_dir: Path) -> bool:
        cfg = self.plan["phase5b"]
        if not cfg.get("enabled", True):
            self.state["stage"] = "phase5c_oorasu_ab"
            self._save_state()
            return True
        s2_cfg = self.plan["stage2"]
        s2_dir = Path(s2_cfg["run_dir"])
        anchor = s2_dir / "ckpts" / "bc_anchor.safetensors"
        work_dir = Path(cfg["work_dir"])
        main_dir = work_dir / "main_hardened"
        main_ckpts = main_dir / "ckpts"
        main_league = main_dir / "league"
        main_ckpts.mkdir(parents=True, exist_ok=True)
        if not (main_league / ".seeded").exists() and (s2_dir / "league").exists() and not self.dry_run:
            seed_league_dir_fast(s2_dir / "league", main_league)

        champ = Path(self.state["champion_ckpt"])
        cycles = int(cfg.get("cycles", 2))
        done_cycles = int(self.state.get("phase5b_cycles_done", 0))
        while done_cycles < cycles:
            if self.stop_requested:
                return False
            exp_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "cluster" / "run_phase5b_exploiters.py"),
                "--hydra-bin",
                str(local_bin),
                "--tables",
                str(self.plan["tables_dir"]),
                "--grp",
                str(self.plan["grp_path"]),
                "--bc-anchor",
                str(anchor),
                "--main-best",
                str(champ),
                "--main-league-dir",
                str(main_league),
                "--work-dir",
                str(work_dir / "exploiters"),
                "--gpus",
                str(self.plan["ngpus"]),
                "--precision",
                str(cfg.get("exploiter_precision", cfg.get("precision", s2_cfg["precision"]))),
                "--eval-precision",
                str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
                "--gens-per-role",
                str(cfg.get("gens_per_role", 25)),
                "--eval-blocks",
                str(cfg.get("eval_blocks_role", 256)),
                "--cycle",
                str(done_cycles),
                "--seed",
                str(int(cfg.get("seed", 55001)) + done_cycles * 1000),
            ]
            if self.dry_run:
                exp_cmd.append("--dry-run")
            exp_state_p = work_dir / "exploiters" / "phase5b_state.json"
            exp_done = False
            if exp_state_p.exists() and not self.dry_run:
                try:
                    es = json.loads(exp_state_p.read_text(encoding="utf-8"))
                    exp_done = any(
                        int(c.get("cycle", -1)) == done_cycles for c in es.get("cycles", [])
                    )
                except (OSError, ValueError, TypeError):
                    exp_done = False
            if exp_done:
                _log(
                    f"[phase5b_hbr_psro] Exploiter cycle {done_cycles}/{cycles} already completed; "
                    "resuming directly into hardening."
                )
            else:
                _log(f"[phase5b_hbr_psro] Running exploiter cycle {done_cycles}/{cycles}...")
                proc = subprocess.run(exp_cmd, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Phase 5B cycle {done_cycles} failed (rc={proc.returncode})"
                    )

            # Hardening phase against newly promoted exploiters.
            h_gens = int(cfg.get("hardening_gens", 80))
            h_latest = main_ckpts / "latest.safetensors"
            h_best = main_ckpts / "best.safetensors"
            in_c = h_latest if h_latest.exists() else champ
            in_has_opt = (
                in_c.exists()
                and read_safetensors_meta(in_c).get("has_optimizer", "").lower() == "true"
            )
            h_reset_opt = (not h_latest.exists()) and (not in_has_opt)
            target_key = f"phase5b_harden_target_c{done_cycles}"
            if target_key not in self.state:
                base_u = read_ckpt_updates(in_c) if (in_c.exists() and in_has_opt) else 0
                self.state[target_key] = base_u + h_gens
                self._save_state()
            target_u = int(self.state[target_key])
            cur_u = read_ckpt_updates(in_c) if (in_c.exists() and in_has_opt) else 0
            rem_h = max(1, target_u - cur_u)
            lam = float(s2_cfg["lambda_p3"])
            h_cmd = [
                str(local_bin),
                "ppo",
                "--v71",
                str(in_c),
                str(h_latest),
                "--gpus",
                str(self.plan["ngpus"]),
                "--anchor-ckpt",
                str(anchor),
                "--eval-ref",
                str(champ),
                "--best-out",
                str(h_best),
                "--league-dir",
                str(main_league),
                "--tables",
                str(self.plan["tables_dir"]),
                "--grp",
                str(self.plan["grp_path"]),
                "--val-bc-dir",
                str(data_dir),
                "--val-bc-dirs",
                "tenhou-houou-2026",
                "--val-bc-manifest",
                str(self.work_dir / f"manifest_val2026_phase5b_c{done_cycles}.tsv"),
                "--val-bc-every",
                "25",
                "--precision",
                str(cfg.get("precision", s2_cfg["precision"])),
                "--eval-precision",
                str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
                "--optimizer",
                "cautious_adamw",
                "--games",
                str(s2_cfg["games"]),
                "--generations",
                str(rem_h),
                "--total-generations",
                str(target_u),
                "--phase-a-gens",
                "1",
                "--phase-b-gens",
                "1",
                "--lambda-p1",
                str(lam),
                "--lambda-p2",
                str(lam),
                "--lambda-p3",
                str(lam),
                "--lambda-lg-p3",
                str(s2_cfg["lambda_lg_p3"]),
                "--no-adaptive-entropy",
                "--ent-disc",
                "0.0004",
                "--ent-call",
                "0.0004",
                "--ent-riichi",
                "0.0006",
                "--ent-kan",
                "0.0002",
                "--epochs",
                "1",
                "--minibatch",
                str(s2_cfg["minibatch"]),
                "--grad-accum",
                str(s2_cfg["grad_accum"]),
                "--critic-warmup",
                "2",
                "--critic-lr",
                str(s2_cfg["critic_lr"]),
                "--critic-min-lr",
                str(s2_cfg["critic_min_lr"]),
                "--critic-wd",
                str(s2_cfg["critic_wd"]),
                "--w-hl21",
                str(s2_cfg["w_hl21"]),
                "--critic-replay-gens",
                str(s2_cfg["critic_replay_gens"]),
                "--critic-steps",
                str(s2_cfg["critic_steps"]),
                "--crn-group",
                "4",
                "--league-frac",
                "0.75",
                "--league-sub-cohorts",
                "4",
                "--grp-refresh-every",
                "0",
                "--save-every",
                "5",
                "--snapshot-every",
                "10",
                "--eval-every",
                "10",
                "--eval-tier1-blocks",
                "256",
                "--eval-tier2-every",
                "50",
                "--eval-tier2-blocks",
                "1024",
                "--eval-cohort-blocks",
                "64",
                "--league-rescan-every",
                "5",
                "--seed",
                str(int(cfg.get("seed", 55001)) + 500 + done_cycles),
                "--run-id",
                f"phase5b_harden_c{done_cycles}",
                "--telemetry",
            ]
            h_lr = cfg.get("lr", "8.0e-6")
            h_min_lr = cfg.get(
                "min_lr",
                "4.0e-6" if in_has_opt else s2_cfg.get("min_lr", "2.0e-6"),
            )
            h_kl_bc = cfg.get("kl_bc", s2_cfg.get("kl_bc"))
            if h_lr is not None:
                h_cmd.extend(["--lr", str(h_lr)])
            if h_min_lr is not None:
                h_cmd.extend(["--min-lr", str(h_min_lr)])
            if h_kl_bc is not None:
                h_cmd.extend(["--kl-bc", str(h_kl_bc)])
            if h_reset_opt:
                h_cmd.append("--reset-opt")
            p5a_cfg = self.plan.get("phase5a", {})
            if p5a_cfg.get("enabled") and self.state.get("phase5a_best_ckpt") == str(champ):
                h_cmd.extend(
                    [
                        "--vrpo",
                        "--vrpo-rank",
                        str(p5a_cfg["vrpo_rank"]),
                        "--vrpo-warmup-gens",
                        "5",
                        "--vrpo-blend",
                        str(p5a_cfg["vrpo_blend_max"]),
                        "--vrpo-lr",
                        str(p5a_cfg["vrpo_lr"]),
                        "--vrpo-steps",
                        str(p5a_cfg["vrpo_steps"]),
                    ]
                )
            rc, progressed, halted_red = self._run_ppo_monitored(
                f"phase5b_harden_c{done_cycles}", h_cmd, main_dir, h_latest
            )
            if halted_red:
                return False
            if self.stop_requested and not self.dry_run:
                return False
            if rc != 0 and not progressed:
                raise RuntimeError(f"Phase 5B hardening failed rc={rc}")
            cand = h_best if h_best.exists() else h_latest
            ev = self._run_eval_v71(
                local_bin,
                cand,
                champ,
                int(cfg.get("eval_blocks_final", 1024)),
                94001 + done_cycles,
                eval_precision=cfg.get("eval_precision"),
            )
            _atomic_write_json(
                self.pipeline_root / "artifacts" / f"phase5b_c{done_cycles}_eval.json", ev
            )
            if h2h_promotes(ev, min_edge=0.5):
                champ = cand
                self.state["phase5b_best_ckpt"] = str(cand)
                self.state["champion_ckpt"] = str(cand)
            done_cycles += 1
            self.state["phase5b_cycles_done"] = done_cycles
            self._save_state()

        self.state["stage"] = "phase5c_oorasu_ab"
        self._save_state()
        return True

    def _run_phase5c_oorasu_ab(self, local_bin: Path) -> bool:
        cfg = self.plan["phase5c"]
        if not cfg.get("enabled", True):
            self.state["stage"] = "completed"
            self._save_state()
            return True
        s2_cfg = self.plan["stage2"]
        anchor = Path(s2_cfg["run_dir"]) / "ckpts" / "bc_anchor.safetensors"
        champ = Path(self.state["champion_ckpt"])
        blocks = int(cfg.get("eval_blocks", 1024))
        lam = float(s2_cfg["lambda_p3"])
        tau = float(cfg.get("oorasu_tau", 0.05))
        seed = int(cfg.get("seed", 59001))

        # Direct paired head-to-head: Champion+Oorasu pMCPA vs Champion (pure neural).
        ev_prec_5c = cfg.get("eval_precision")
        ev_ab = self._run_eval_v71(
            local_bin,
            champ,
            champ,
            blocks,
            seed,
            eval_precision=ev_prec_5c,
            extra_args=[
                "--oorasu-pmcpa",
                "--oorasu-grp",
                str(self.plan["grp_path"]),
                "--oorasu-lambda",
                str(lam),
                "--oorasu-tau",
                str(tau),
            ],
        )
        ev_vs_anc = self._run_eval_v71(
            local_bin,
            champ,
            anchor,
            blocks,
            seed + 1,
            eval_precision=ev_prec_5c,
            extra_args=[
                "--oorasu-pmcpa",
                "--oorasu-grp",
                str(self.plan["grp_path"]),
                "--oorasu-lambda",
                str(lam),
                "--oorasu-tau",
                str(tau),
            ],
        )
        report = {
            "completed_ts": round(time.time(), 2),
            "job_id": self.job_id,
            "champion_ckpt": str(champ),
            "stage2_best_ckpt": self.state.get("stage2_best_ckpt", ""),
            "phase5_base_ckpt": self.state.get("phase5_base_ckpt", ""),
            "phase5a_best_ckpt": self.state.get("phase5a_best_ckpt", ""),
            "phase5b_best_ckpt": self.state.get("phase5b_best_ckpt", ""),
            "oorasu_ab_vs_self": ev_ab,
            "champion_oorasu_vs_anchor": ev_vs_anc,
        }
        _atomic_write_json(self.pipeline_root / "FINAL_CHAMPION_REPORT.json", report)
        self.state["stage"] = "completed"
        self._save_state()
        _log(
            f"AUTONOMOUS PIPELINE COMPLETED! Report -> {self.pipeline_root / 'FINAL_CHAMPION_REPORT.json'}"
        )
        return True

    def _maybe_chain_next_job(self) -> None:
        if self.dry_run or not self.plan.get("auto_chain_sbatch", False):
            return
        if self.state.get("stage") == "completed":
            return
        if self.red_halt_path.exists() or self.crash_halt_path.exists():
            return
        jname = str(self.plan.get("slurm_job_name", "h3_auto_4g"))
        if slurm_has_pending_successor(jname, self.job_id):
            _log(f"Pending successor Slurm job ({jname}) already queued; skipping self-submit.")
            return
        slurm_script = Path(str(self.plan.get("slurm_script", "")))
        if not slurm_script.exists():
            return
        cmd = ["sbatch"]
        if self.job_id.isdigit():
            cmd.append(f"--dependency=afterany:{self.job_id}")
        cmd.append(str(slurm_script))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        _log(f"Self-chained successor job: rc={proc.returncode} out={proc.stdout.strip()}")

    def run(self) -> int:
        if self.red_halt_path.exists():
            _log(f"RED halt sentinel exists ({self.red_halt_path}); refusing to run.")
            return 2
        if self.crash_halt_path.exists():
            _log(f"Crash-loop halt sentinel exists ({self.crash_halt_path}); refusing to run.")
            return 3

        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT, self._handle_signal)

        self.lock.acquire(auto_takeover_legacy=self.auto_takeover_legacy)
        try:
            local_bin, data_dir = stage_nvme_assets(
                Path(self.plan["hydra_bin"]),
                str(self.plan.get("binary_sha256", "")),
                Path(self.plan["val2026_tar"]),
                self.work_dir,
                dry_run=self.dry_run,
            )
            while not self.stop_requested and self.state["stage"] != "completed":
                st = self.state["stage"]
                _log(f"=== Entering stage: {st} (job={self.job_id}) ===")
                if st == "stage2_rl":
                    cont = self._run_stage2(local_bin, data_dir)
                elif st == "stage2_post_eval":
                    cont = self._run_stage2_post_eval(local_bin)
                elif st == "phase5a_vrpo":
                    cont = self._run_phase5a_vrpo(local_bin, data_dir)
                elif st == "phase5b_hbr_psro":
                    cont = self._run_phase5b_hbr_psro(local_bin, data_dir)
                elif st == "phase5c_oorasu_ab":
                    cont = self._run_phase5c_oorasu_ab(local_bin)
                else:
                    raise ValueError(f"Unknown pipeline stage: {st}")
                if not cont:
                    break
            if self.red_halt_path.exists() or self.crash_halt_path.exists():
                return 2
            if self.state["stage"] != "completed":
                self._maybe_chain_next_job()
            return 0
        finally:
            self.lock.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hydra3 v7.1 Autonomous Multi-Day ACES Pipeline Driver"
    )
    ap.add_argument("--plan", type=Path, required=True, help="Path to pipeline_plan.json")
    ap.add_argument(
        "--pipeline-root", type=Path, required=True, help="Pipeline state/lock directory"
    )
    ap.add_argument("--work-dir", type=Path, required=True, help="Node-local NVMe work directory")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-auto-takeover-legacy", action="store_true")
    ap.add_argument("--write-default-plan", action="store_true")
    ap.add_argument("--root", type=Path, default=Path("/scratch/group/p.cis260466.000/u.sk348235"))
    ap.add_argument("--hydra-bin", type=Path, default=None)
    ap.add_argument("--binary-sha256", default="")
    args = ap.parse_args(argv)

    if args.write_default_plan:
        hbin = args.hydra_bin or (args.root / "bin" / "hydra3_stage2_p5")
        sha = args.binary_sha256 or (sha256_file(hbin) if hbin.exists() else "")
        _atomic_write_json(args.plan, default_plan(args.root, hbin, sha))
        _log(f"Wrote default pipeline plan -> {args.plan}")
        return 0

    drv = AutonomousPipelineDriver(
        args.plan,
        args.pipeline_root,
        args.work_dir,
        str(args.job_id),
        dry_run=args.dry_run,
        auto_takeover_legacy=not args.no_auto_takeover_legacy,
    )
    return drv.run()


if __name__ == "__main__":
    raise SystemExit(main())
