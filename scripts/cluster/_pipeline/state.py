"""State persistence, Slurm lock/handoff, checkpoint I/O, NVMe staging, and GPU telemetry."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
MONITORING_DIR = SCRIPTS_DIR / "monitoring"
for _p in (str(SCRIPTS_DIR), str(MONITORING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common.gpu_telemetry import sample_nvidia_smi_gpus  # noqa: E402
from _common.jsonl_io import atomic_write_json as _atomic_write_json  # noqa: E402
from _common.safetensors_io import (  # noqa: E402
    read_ckpt_updates,
    read_safetensors_meta,
    sha256_file,
)

__all__ = [
    "MONITORING_DIR",
    "REPO_ROOT",
    "SCRIPTS_DIR",
    "SCRIPT_DIR",
    "ActiveJobLock",
    "TelemetrySampler",
    "_atomic_copy",
    "_atomic_write_json",
    "_facade_attr",
    "_link_or_copy",
    "_log",
    "copy_ckpt_with_companions",
    "default_plan",
    "read_ckpt_updates",
    "read_safetensors_meta",
    "seed_league_dir_fast",
    "sha256_file",
    "slurm_has_pending_successor",
    "slurm_job_is_active",
    "stage_nvme_assets",
    "tail_last_ppo_gen",
    "verify_checkpoint_and_companions",
    "wait_for_legacy_safe_boundary",
]


def _facade_attr(name: str, default: Any) -> Any:
    """Honor monkeypatches applied to the `autonomous_pipeline_driver` facade module."""
    mod = sys.modules.get("autonomous_pipeline_driver")
    return getattr(mod, name, default) if mod is not None else default


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [auto-pipeline] {msg}", flush=True)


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


def verify_checkpoint_and_companions(ckpt_path: Path) -> tuple[bool, int, str]:
    """Verify latest.safetensors is readable and matches EMA/priv companions."""
    if not ckpt_path.exists():
        return False, 0, "missing"
    try:
        main_u = read_ckpt_updates(ckpt_path)
    except (OSError, ValueError, struct.error) as exc:
        return False, 0, f"unreadable main: {exc}"
    stem = ckpt_path.with_suffix("")
    for suffix in (".ema.safetensors", ".priv.safetensors", ".priv_ema.safetensors"):
        comp = Path(str(stem) + suffix)
        if comp.exists():
            try:
                cu = read_ckpt_updates(comp)
            except (OSError, ValueError, struct.error) as exc:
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
    is_active = _facade_attr("slurm_job_is_active", slurm_job_is_active)
    metrics_p = stage2_dir / "metrics.jsonl"
    latest_p = stage2_dir / "ckpts" / "latest.safetensors"
    t0 = time.time()
    init_u = read_ckpt_updates(latest_p) if latest_p.exists() else 0
    _log(
        f"Legacy job {legacy_job_id} active on {stage2_dir}; waiting for clean saved_ckpt "
        f"boundary (current updates={init_u}, timeout={timeout_secs:.0f}s)..."
    )
    while time.time() - t0 < timeout_secs:
        if not is_active(legacy_job_id):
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
                    if not is_active(legacy_job_id):
                        return True
                    time.sleep(2.0)
                return not is_active(legacy_job_id)
            _log(f"Waiting for commit settle: ok={ok} u={u} gen={gen} age={age_s:.1f}s ({reason})")
        time.sleep(poll_secs)
    return False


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
        is_active = _facade_attr("slurm_job_is_active", slurm_job_is_active)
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
                if holder and is_active(holder):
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
                if legacy_jid and legacy_jid != self.job_id and is_active(legacy_jid):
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
        is_active = _facade_attr("slurm_job_is_active", slurm_job_is_active)
        if not self.handoff_path.exists():
            return None
        req: dict[str, Any] | None = None
        with contextlib.suppress(OSError, ValueError):
            req = json.loads(self.handoff_path.read_text(encoding="utf-8"))
        if not isinstance(req, dict):
            return None
        req_by = str(req.get("requested_by", ""))
        if req_by and req_by != self.job_id and (not req_by.isdigit() or is_active(req_by)):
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
    """Appends cluster_gpu_stats JSONL compatible with remote_clearml_bridge.py."""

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
        while not self._stop.is_set():
            now = time.time()
            pid = None
            pid_alive = 0
            with contextlib.suppress(OSError, ValueError):
                pid = int(self.pid_path.read_text(encoding="utf-8").strip())
                os.kill(pid, 0)
                pid_alive = 1
            gpus = sample_nvidia_smi_gpus(timeout_s=10.0)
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
