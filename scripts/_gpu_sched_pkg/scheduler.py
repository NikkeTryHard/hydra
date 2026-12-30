"""Stale-aware resource cache and 2D VRAM/RAM backfill scheduler."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
