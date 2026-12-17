"""Direct NVML telemetry, stale-aware resource cache, and 2D VRAM/RAM backfill scheduler."""

from __future__ import annotations

import ctypes as ct
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

NVML_SUCCESS, NVML_ERR_INSUFF = 0, 7
NVML_VALUE_NOT_AVAILABLE_U64 = 0xFFFFFFFFFFFFFFFF
_U32, _U64, _VP = ct.c_uint, ct.c_ulonglong, ct.c_void_p


def _cs(name: str, spec: str, ptr: tuple[str, Any] | None = None) -> type[ct.Structure]:
    fs = [(x[:-2], _U32 if x[-1] == "I" else _U64) for x in spec.split()] + ([ptr] if ptr else [])
    return type(name, (ct.Structure,), {"_fields_": fs})


NvmlMemoryV2 = _cs("NvmlMemoryV2", "version:I total:Q reserved:Q free:Q used:Q")
_PI2 = "pid:I usedGpuMemory:Q gpuInstanceId:I computeInstanceId:I"
NvmlProcessInfoV2 = _cs("NvmlProcessInfoV2", _PI2)
NvmlProcessDetailV1 = _cs("NvmlProcessDetailV1", f"{_PI2} usedGpuCcProtectedMemory:Q")
_PL_PTR = ("procArray", ct.POINTER(NvmlProcessDetailV1))
NvmlProcessDetailListV1 = _cs(
    "NvmlProcessDetailListV1", "version:I mode:I numProcArrayEntries:I", _PL_PTR
)


def _tree_rss_mb(root_pid: int) -> tuple[int, int]:
    seen, stack, rss, hwm = set(), [root_pid], 0, 0
    while stack:
        if (pid := stack.pop()) <= 0 or pid in seen or not os.path.isdir(td := f"/proc/{pid}/task"):
            continue
        seen.add(pid)
        with suppress(OSError, ValueError, IndexError), open(f"/proc/{pid}/status", "rb") as f:
            for ln in f:
                if ln.startswith(b"VmRSS:"):
                    rss += int(ln.split()[1])
                elif ln.startswith(b"VmHWM:"):
                    hwm = max(hwm, int(ln.split()[1]))
        with suppress(OSError), os.scandir(td) as ents:
            for e in ents:
                with suppress(OSError):
                    t = Path(e.path, "children").read_text("utf-8").split()
                    stack.extend(int(x) for x in t if x.isdigit() and int(x) not in seen)
    return rss >> 10, max(rss, hwm) >> 10


def read_cgroup_memory_peak_mb() -> int | None:
    """Read kernel-exact cgroup v2 `memory.peak` (MiB) for the active scope, or None."""
    with suppress(OSError, ValueError):
        for ln in Path("/proc/self/cgroup").read_text("utf-8").splitlines():
            if ln.startswith("0::"):
                p = Path("/sys/fs/cgroup") / ln[3:].strip().lstrip("/") / "memory.peak"
                return max(0, int(p.read_text("utf-8").strip()) >> 20)
    return None


_BARE_UUID_PREFIXES = frozenset({"GPU-", "MIG-", "MIG-GPU-"})


def _resolve_gpu_selector(device_index: int | str | None = None) -> int | str:
    """Normalize explicit index/UUID or resolve first GPU from `CUDA_VISIBLE_DEVICES`."""
    if device_index is None:
        raw = os.environ.get("CUDA_VISIBLE_DEVICES")
        if raw is None:
            raw = (
                os.environ.get("HYDRA3_MPS_TARGET_DEVICES")
                or os.environ.get("HYDRA3_MPS_ORIG_CUDA_VISIBLE_DEVICES")
                or ""
            )
    elif isinstance(device_index, int):
        return max(0, device_index)
    else:
        raw = device_index
    # Per CUDA spec, halt at the first token rather than skipping past leading empty/invalid entries.
    tok = raw.split(",", 1)[0].strip()
    if not tok:
        return 0
    if tok.isascii() and tok.isdigit():
        return int(tok)
    if tok.startswith(("GPU-", "MIG-")) and tok not in _BARE_UUID_PREFIXES:
        return tok
    return 0


class NvmlMonitor:
    """Direct `ctypes` NVML + `/proc` per-pgid VRAM/RAM monitor with `nvidia-smi` fallback."""

    def __init__(self, device_index: int | str | None = None) -> None:
        self._idx: int | str = _resolve_gpu_selector(device_index)
        self._lib: Any = None
        self._dev: _VP | None = None
        self._ready, self._tried, self._cap = False, False, 128
        self._lock, self._poll_lock = threading.Lock(), threading.Lock()
        self._stop_ev = threading.Event()
        self._jobs: dict[int, list[int]] = {}  # pgid -> [fast, cur_r, peak_r, cur_v, peak_v]
        self._pid_pgid: dict[int, int] = {}
        self._pid_mps: dict[int, bool] = {}
        self._thr: threading.Thread | None = None
        self.last_total_vram_mb: int = 0
        self.last_free_vram_mb: int | None = None
        self.peak_total_vram_mb: int = 0
        self.peak_host_ram_mb: int = 0

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _lookup_uuid_prefix(self, lib: Any, prefix: str, dev: _VP) -> int:
        if not prefix or prefix in _BARE_UUID_PREFIXES:
            return -1
        cnt = _U32(0)
        lib.nvmlDeviceGetCount_v2.argtypes = [ct.POINTER(_U32)]
        lib.nvmlDeviceGetCount_v2.restype = ct.c_int
        lib.nvmlDeviceGetUUID.argtypes = [_VP, ct.c_char_p, _U32]
        lib.nvmlDeviceGetUUID.restype = ct.c_int
        if lib.nvmlDeviceGetCount_v2(ct.byref(cnt)) != NVML_SUCCESS:
            return -1
        is_mig = prefix.startswith("MIG-")
        has_mig_api = (
            is_mig
            and hasattr(lib, "nvmlDeviceGetMaxMigDeviceCount")
            and hasattr(lib, "nvmlDeviceGetMigDeviceHandleByIndex")
        )
        if has_mig_api:
            lib.nvmlDeviceGetMaxMigDeviceCount.argtypes = [_VP, ct.POINTER(_U32)]
            lib.nvmlDeviceGetMaxMigDeviceCount.restype = ct.c_int
            lib.nvmlDeviceGetMigDeviceHandleByIndex.argtypes = [_VP, _U32, ct.POINTER(_VP)]
            lib.nvmlDeviceGetMigDeviceHandleByIndex.restype = ct.c_int
        matches: list[tuple[int, str]] = []
        for i in range(int(cnt.value)):
            cand = _VP()
            if lib.nvmlDeviceGetHandleByIndex_v2(i, ct.byref(cand)) != NVML_SUCCESS:
                continue
            if is_mig:
                if not has_mig_api:
                    continue
                max_mig = _U32(0)
                if lib.nvmlDeviceGetMaxMigDeviceCount(cand, ct.byref(max_mig)) != NVML_SUCCESS:
                    continue
                for mi in range(int(max_mig.value)):
                    mig_dev = _VP()
                    if (
                        lib.nvmlDeviceGetMigDeviceHandleByIndex(cand, mi, ct.byref(mig_dev))
                        != NVML_SUCCESS
                    ):
                        continue
                    buf = ct.create_string_buffer(96)
                    if lib.nvmlDeviceGetUUID(mig_dev, buf, len(buf)) == NVML_SUCCESS:
                        full = buf.value.decode("utf-8", errors="replace")
                        if full.startswith(prefix):
                            matches.append((int(mig_dev.value or 0), full))
            else:
                buf = ct.create_string_buffer(96)
                if lib.nvmlDeviceGetUUID(cand, buf, len(buf)) == NVML_SUCCESS:
                    full = buf.value.decode("utf-8", errors="replace")
                    if full.startswith(prefix):
                        matches.append((int(cand.value or 0), full))
        if len(matches) != 1:
            return -1
        dev.value = matches[0][0]
        self._idx = matches[0][1]
        return NVML_SUCCESS

    def _ensure_nvml(self) -> bool:
        with self._lock:
            if self._tried:
                return self._ready
            self._tried = True
            with suppress(OSError, AttributeError):
                lib: Any = ct.CDLL("libnvidia-ml.so.1")
                lib.nvmlInit_v2.restype = lib.nvmlShutdown.restype = ct.c_int
                lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [_U32, ct.POINTER(_VP)]
                lib.nvmlDeviceGetHandleByIndex_v2.restype = ct.c_int
                lib.nvmlDeviceGetMemoryInfo_v2.argtypes = [_VP, ct.POINTER(NvmlMemoryV2)]
                lib.nvmlDeviceGetMemoryInfo_v2.restype = ct.c_int
                if hasattr(lib, "nvmlDeviceGetHandleByUUID"):
                    lib.nvmlDeviceGetHandleByUUID.argtypes = [ct.c_char_p, ct.POINTER(_VP)]
                    lib.nvmlDeviceGetHandleByUUID.restype = ct.c_int
                dev = _VP()
                if lib.nvmlInit_v2() == NVML_SUCCESS:
                    if isinstance(self._idx, str):
                        rc = (
                            lib.nvmlDeviceGetHandleByUUID(self._idx.encode("utf-8"), ct.byref(dev))
                            if hasattr(lib, "nvmlDeviceGetHandleByUUID")
                            else -1
                        )
                        if (
                            rc != NVML_SUCCESS
                            and hasattr(lib, "nvmlDeviceGetCount_v2")
                            and hasattr(lib, "nvmlDeviceGetUUID")
                        ):
                            rc = self._lookup_uuid_prefix(lib, self._idx, dev)
                    else:
                        rc = lib.nvmlDeviceGetHandleByIndex_v2(self._idx, ct.byref(dev))
                    if rc == NVML_SUCCESS:
                        self._lib, self._dev, self._ready = lib, dev, True
                    else:
                        lib.nvmlShutdown()
            return self._ready

    def close(self) -> None:
        self.stop(timeout=2.0)
        with self._poll_lock, self._lock:
            if self._thr is not None and self._thr.is_alive():
                return
            with suppress(OSError, AttributeError):
                if self._ready and self._lib is not None:
                    self._lib.nvmlShutdown()
            self._ready, self._lib, self._dev = False, None, None

    def _smi(self, flag: str) -> list[list[str]]:
        cmd = ["nvidia-smi", f"--id={self._idx}", flag, "--format=csv,noheader,nounits"]
        with suppress(OSError, subprocess.SubprocessError):
            p = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=5,
            )
            if p.returncode == 0:
                return [[x.strip() for x in ln.split(",")] for ln in p.stdout.splitlines() if ln]
        return []

    def memory_info_mb(self) -> tuple[int, int, int]:
        """Return `(total_mb, free_mb, used_mb)` via NVML v2 or `nvidia-smi` fallback."""
        if self._ensure_nvml():
            with self._lock:
                lib, dev = self._lib, self._dev
            if lib is not None and dev is not None:
                mem = NvmlMemoryV2(version=ct.sizeof(NvmlMemoryV2) | (2 << 24))
                if lib.nvmlDeviceGetMemoryInfo_v2(dev, ct.byref(mem)) == NVML_SUCCESS:
                    return int(mem.total >> 20), int(mem.free >> 20), int(mem.used >> 20)
        for p in self._smi("--query-gpu=memory.total,memory.free,memory.used"):
            with suppress(ValueError, IndexError):
                return int(float(p[0])), int(float(p[1])), int(float(p[2]))
        return 0, 0, 0

    def _nvml_procs(self, lib: Any, dev: _VP) -> list[tuple[int, int]]:
        rows: list[tuple[int, int]] = []
        done_modes: set[int] = set()
        if (dfn := getattr(lib, "nvmlDeviceGetRunningProcessDetailList", None)) is not None:
            dfn.argtypes, dfn.restype = [_VP, ct.POINTER(NvmlProcessDetailListV1)], ct.c_int
            ver = ct.sizeof(NvmlProcessDetailListV1) | (1 << 24)
            for mode in (2, 0):  # MPS, COMPUTE
                for _ in range(2):
                    buf = (NvmlProcessDetailV1 * self._cap)()
                    pl = NvmlProcessDetailListV1(ver, mode, self._cap, buf)
                    if (rc := dfn(dev, ct.byref(pl))) == NVML_ERR_INSUFF:
                        self._cap = max(self._cap * 2, int(pl.numProcArrayEntries) + 16)
                        continue
                    if rc == NVML_SUCCESS:
                        done_modes.add(mode)
                        rows += [
                            (int(b.pid), int(b.usedGpuMemory))
                            for b in buf[: int(pl.numProcArrayEntries)]
                        ]
                    break
            if done_modes == {2, 0}:
                return rows
        for mode, k in ((2, "MPSCompute"), (0, "Compute")):
            if mode in done_modes:
                continue
            if (fn := getattr(lib, f"nvmlDeviceGet{k}RunningProcesses_v3", None)) is None:
                continue
            fn.argtypes = [_VP, ct.POINTER(_U32), ct.POINTER(NvmlProcessInfoV2)]
            fn.restype = ct.c_int
            for _ in range(2):
                cnt, buf = _U32(self._cap), (NvmlProcessInfoV2 * self._cap)()
                if (rc := fn(dev, ct.byref(cnt), buf)) == NVML_ERR_INSUFF:
                    self._cap = max(self._cap * 2, int(cnt.value) + 16)
                    continue
                if rc == NVML_SUCCESS:
                    rows += [(int(b.pid), int(b.usedGpuMemory)) for b in buf[: int(cnt.value)]]
                break
        return rows

    def running_process_vram_mb(self) -> dict[int, int]:
        """Return `{pid: vram_mb}` across compute + MPS clients, excluding MPS servers."""
        lib: Any = None
        dev: _VP | None = None
        if self._ensure_nvml():
            with self._lock:
                lib, dev = self._lib, self._dev
        if lib is not None and dev is not None:
            raw = self._nvml_procs(lib, dev)
        else:
            raw = [
                (int(p[0]), int(float(p[1])) << 20)
                for p in self._smi("--query-compute-apps=pid,used_gpu_memory")
                if len(p) >= 2 and p[0].isdigit() and p[1].replace(".", "", 1).isdigit()
            ]
        out, live = {}, set()
        for pid, ub in raw:
            if pid > 0 and ub != NVML_VALUE_NOT_AVAILABLE_U64:
                live.add(pid)
                if pid not in self._pid_mps:
                    c = ""
                    with suppress(OSError):
                        c = Path(f"/proc/{pid}/comm").read_text("utf-8", "replace")
                    self._pid_mps[pid] = c.startswith("nvidia-cuda-mps")
                if not self._pid_mps[pid]:
                    out[pid] = max(out.get(pid, 0), int(ub >> 20))
        self._pid_mps = {p: v for p, v in self._pid_mps.items() if p in live}
        return out

    def register_job(self, pgid: int, _label: str = "", *, fast_poll: bool = False) -> None:
        with self._lock:
            self._jobs[pgid] = [int(fast_poll), 0, 0, 0, 0]

    def unregister_job(self, pgid: int, *, wait4_maxrss_kib: int = 0) -> tuple[int, int]:
        with self._lock:
            st = self._jobs.pop(pgid, None)
        return max(st[2] if st else 0, wait4_maxrss_kib >> 10), (st[4] if st else 0)

    def job_usage_mb(self, pgid: int) -> tuple[int, int]:
        with self._lock:
            return (st[1], st[3]) if (st := self._jobs.get(pgid)) else (0, 0)

    def poll_once(self) -> tuple[int, int, int]:
        with self._poll_lock:
            tot, free, used = self.memory_info_mb()
            with self._lock:
                has_jobs = bool(self._jobs)
            pv = self.running_process_vram_mb() if has_jobs else {}
            pg_v: dict[int, int] = {}
            for pid, mb in pv.items():
                if (pg := self._pid_pgid.get(pid)) is None:
                    with suppress(OSError, ValueError):
                        raw = Path(f"/proc/{pid}/stat").read_text("utf-8", "replace")
                        if (rp := raw.rfind(")")) >= 0 and len(f := raw[rp + 2 :].split()) > 2:
                            pg = int(f[2])
                if pg is not None:
                    self._pid_pgid[pid], pg_v[pg] = pg, pg_v.get(pg, 0) + mb
            self._pid_pgid = {p: g for p, g in self._pid_pgid.items() if p in pv}
            with self._lock:
                if tot > 0:
                    self.last_total_vram_mb = tot
                    self.last_free_vram_mb = free
                    self.peak_total_vram_mb = max(self.peak_total_vram_mb, used)
                pgids = list(self._jobs)
            tot_r = 0
            for pgid in pgids:
                cr, fr = _tree_rss_mb(pgid)
                cv, tot_r = pg_v.get(pgid, 0), tot_r + cr
                with self._lock:
                    if (st := self._jobs.get(pgid)) is not None:
                        st[1:] = [cr, max(st[2], fr), cv, max(st[4], cv)]
            with self._lock:
                self.peak_host_ram_mb = max(self.peak_host_ram_mb, tot_r)
            return tot, free, used

    def start(self) -> None:
        if self._thr and self._thr.is_alive():
            return
        self._stop_ev.clear()
        self._thr = threading.Thread(target=self._loop, name="hydra3-nvml-mon", daemon=True)
        self._thr.start()

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            self.poll_once()
            with self._lock:
                fast = any(st[0] or st[4] == 0 for st in self._jobs.values())
            self._stop_ev.wait(0.025 if fast else 0.075)

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_ev.set()
        thr = self._thr
        if thr is not None:
            thr.join(timeout=min(2.0, max(0.0, timeout)))
            if not thr.is_alive():
                self._thr = None


class ResourceStatsDB:
    """Schema v2 stale-aware resource cache (`dt`, `ram_mb`, `vram_mb`, `code_sig`, `n`)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path, self.tests = "", {}
        if path is not None:
            self.load(path)

    def load(self, path: str | Path) -> None:
        self.path, self.tests = str(path), {}
        with suppress(OSError, json.JSONDecodeError):
            d = json.loads(Path(self.path).read_text("utf-8"))
            if isinstance(d, dict) and isinstance(d.get("tests"), dict):
                self.tests = {str(k): dict(v) for k, v in d["tests"].items() if isinstance(v, dict)}

    def save(self, path: str | Path | None = None) -> None:
        if not (tgt := str(path) if path is not None else self.path):
            return
        os.makedirs(parent := os.path.dirname(os.path.abspath(tgt)), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_stats_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 2, "tests": self.tests}, f, separators=(",", ":"))
            os.replace(tmp, tgt)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp)
            raise

    def classify_estimate(
        self, key: str, cur_sig: str, def_ram: int, def_vram: int, *, default_dt: float = 2.0
    ) -> tuple[str, float, int, int]:
        """Return `(state, est_dt, est_ram_mb, est_vram_mb)` for `FRESH` / `STALE` / `COLD`."""
        if (rec := self.tests.get(key)) is None:
            return "COLD", float(default_dt), int(def_ram), int(def_vram)
        dt0 = max(0.05, float(rec.get("dt", default_dt)))
        r0, v0 = max(0, int(rec.get("ram_mb", 0))), max(0, int(rec.get("vram_mb", 0)))
        if cur_sig and rec.get("code_sig") == cur_sig and rec.get("n", 0) >= 1:
            er = math.ceil(1.15 * r0) if r0 else int(def_ram)
            ev = 0 if (def_vram == 0 and v0 == 0) else (math.ceil(1.15 * v0) if v0 else 384)
            return "FRESH", dt0, er, ev
        er = max(math.ceil(1.50 * r0), r0 + 1024 if r0 else 0, int(def_ram))
        ev_s = max(math.ceil(1.50 * v0), v0 + 1024 if v0 else 0, int(def_vram))
        return "STALE", max(dt0 * 1.25, 1.0), er, (0 if (def_vram == 0 and v0 == 0) else ev_s)

    def record_result(
        self, key: str, code_sig: str, dt: float, ram_mb: int, vram_mb: int, *, solo: bool = True
    ) -> str | None:
        """Recalibrate `STALE`/`COLD` (flag >35% >=256 MiB VRAM jump) or decay `FRESH` peak."""
        rec, mdt = self.tests.get(key), max(0.001, float(dt))
        mr, mv = max(0, int(ram_mb)), max(0, int(vram_mb))
        if rec is None or not code_sig or str(rec.get("code_sig", "")) != code_sig:
            ov = max(0, int(rec.get("vram_mb", 0))) if rec is not None else 0
            row = {"dt": round(mdt, 3), "ram_mb": mr, "vram_mb": mv, "code_sig": code_sig, "n": 1}
            self.tests[key] = row
            if ov > 0 and mv > ov * 1.35 and mv - ov >= 256:
                return f"VRAM jump on {key}: {ov} -> {mv} MiB (+{round((mv - ov) * 100.0 / ov)}%)"
            return None
        r0, v0 = max(0, int(rec.get("ram_mb", 0))), max(0, int(rec.get("vram_mb", 0)))
        # Only decay peaks on verified solo runs (or uninitialized 0 baselines);
        # concurrent runs absorb higher peaks without decaying below cached peaks.
        nr = int(max(mr, round(0.95 * r0)) if (solo or r0 == 0) else max(r0, mr))
        nv = int(max(mv, round(0.95 * v0)) if (solo or v0 == 0) else max(v0, mv))
        ndt = round(0.30 * float(rec.get("dt", mdt)) + 0.70 * mdt, 3)
        n1 = int(rec.get("n", 0)) + 1
        self.tests[key] = {"dt": ndt, "ram_mb": nr, "vram_mb": nv, "code_sig": code_sig, "n": n1}
        return None


@dataclass(frozen=True)
class JobEstimate:
    label: str
    state: str
    est_dt: float
    est_ram_mb: int
    est_vram_mb: int
    exclusive_probe: bool = False


@dataclass
class RunningJob:
    label: str
    est_dt: float
    est_ram_mb: int
    est_vram_mb: int
    start_t: float
    cur_ram_mb: int = 0
    cur_vram_mb: int = 0
    state: str = "FRESH"
    exclusive_probe: bool = False
    pgid: int = 0


@dataclass(frozen=True)
class CompletedJob:
    label: str
    dt: float
    ram_mb: int = 0
    vram_mb: int = 0
    note: str = ""


def effective_avail_vram_mb(free_mb: int, rgpu: Sequence[RunningJob], res_mb: int = 1024) -> int:
    return free_mb - res_mb - sum(max(0, j.est_vram_mb - j.cur_vram_mb) for j in rgpu)


def effective_avail_ram_mb(headroom: int, running: Sequence[RunningJob], floor: int = 2048) -> int:
    return headroom - floor - sum(max(0, j.est_ram_mb - j.cur_ram_mb) for j in running)


def lpt_sort_key(j: JobEstimate, vtot: int = 12288, rtot: int = 32768) -> tuple[float, float, str]:
    return (-j.est_dt, -max(j.est_vram_mb / max(1, vtot), j.est_ram_mb / max(1, rtot)), j.label)


def can_admit(
    cand: JobEstimate,
    free_vram_mb: int,
    headroom_ram_mb: int,
    running: Sequence[RunningJob],
    *,
    vram_reserve_mb: int = 1024,
    ram_floor_mb: int = 2048,
    is_backfill: bool = False,
    head: JobEstimate | None = None,
    now: float | None = None,
    max_cold_gpu: int = 2,
) -> bool:
    """2D VRAM+RAM-credit admission check with EASY conservative backfilling."""
    rgpu, gpu = [j for j in running if j.est_vram_mb > 0], cand.est_vram_mb > 0
    excl = (gpu and any(j.exclusive_probe for j in rgpu)) or (
        cand.exclusive_probe and bool(rgpu if gpu else running)
    )
    if excl or (
        is_backfill
        and (
            cand.state == "STALE"
            or cand.exclusive_probe
            or (head is not None and head.exclusive_probe)
        )
    ):
        return False
    va = effective_avail_vram_mb(free_vram_mb, rgpu, vram_reserve_mb)
    ra = effective_avail_ram_mb(headroom_ram_mb, running, ram_floor_mb)
    if not is_backfill and not (rgpu if gpu else running):
        ok = cand.est_vram_mb <= va and cand.est_ram_mb <= ra
        return (not gpu) or ok or (free_vram_mb >= 2048 and headroom_ram_mb >= 1024)
    if gpu and cand.state == "COLD" and sum(j.state == "COLD" for j in rgpu) >= max_cold_gpu:
        return False
    if cand.est_ram_mb > ra or (gpu and cand.est_vram_mb > va):
        return False
    if not (is_backfill and head is not None and gpu and rgpu):
        return True
    t0, av, ar, ws = (time.monotonic() if now is None else now), va, ra, 0.0
    rems = sorted(((max(0.25, j.est_dt - (t0 - j.start_t)), j) for j in rgpu), key=lambda x: x[0])
    for rs, rj in rems:
        av += max(rj.est_vram_mb, rj.cur_vram_mb)
        ar += max(rj.est_ram_mb, rj.cur_ram_mb)
        ws = rs
        if av >= head.est_vram_mb and ar >= head.est_ram_mb:
            break
    return cand.est_dt <= ws * 0.90 or (
        cand.est_vram_mb <= av - head.est_vram_mb and cand.est_ram_mb <= ar - head.est_ram_mb
    )


def pick_admissible_index(
    pending: Sequence[JobEstimate],
    fv: int,
    hr: int,
    running: Sequence[RunningJob],
    *,
    allow_solo_when_idle: bool = True,
    **kw: Any,
) -> int | None:
    """Return index of next admissible job (head first, then EASY backfill scan)."""
    if not pending:
        return None
    for i, job in enumerate(pending):
        head = pending[0] if i > 0 else None
        if can_admit(job, fv, hr, running, is_backfill=i > 0, head=head, **kw):
            return i
    if allow_solo_when_idle and not running:
        return 0
    return None


def format_resource_hog_summary(
    completed: Sequence[CompletedJob],
    *,
    prefix: str = "[telemetry]",
    top_k: int = 5,
    header_stats: str = "",
) -> str:
    """Format compact Top-K Slowest / Top-K Peak VRAM / Top-K Peak RAM summary lines."""
    if not completed:
        return ""
    lines = [f"{prefix} {header_stats}"] if header_stats else []
    hr, hv = any(j.ram_mb > 0 for j in completed), any(j.vram_mb > 0 for j in completed)
    slow = sorted(completed, key=lambda j: (-j.dt, j.label))[:top_k]
    lines.append(f"{prefix} Top-{len(slow)} Slowest:")
    for r, j in enumerate(slow, 1):
        rm = f" | RAM {j.ram_mb:6,d} MiB" if hr else ""
        vm = f" | VRAM {j.vram_mb:6,d} MiB" if hv else ""
        lines.append(f"  {r}. {j.dt:6.2f}s{rm}{vm} | {j.label}{f'  [{j.note}]' if j.note else ''}")
    for title, attr in (("Peak VRAM", "vram_mb"), ("Peak RAM", "ram_mb")):
        cands = [j for j in completed if getattr(j, attr) > 0]
        if top := sorted(cands, key=lambda j: (-getattr(j, attr), -j.dt))[:top_k]:
            lines.append(f"{prefix} Top-{len(top)} {title}:")
            for r, j in enumerate(top, 1):
                v, nt = getattr(j, attr), f"  [{j.note}]" if j.note else ""
                lines.append(f"  {r}. {v:6,d} MiB ({j.dt:5.1f}s) | {j.label}{nt}")
    return "\n".join(lines)
