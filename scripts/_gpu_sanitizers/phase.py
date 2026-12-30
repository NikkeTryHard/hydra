"""Parallel sanitizer phase scheduling, retries, and MPS/NVML lifecycle."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress

from _gpu_sched import (
    CompletedJob,
    JobEstimate,
    ResourceStatsDB,
    RunningJob,
    pick_admissible_index,
)
from _mem_guard import read_effective_headroom_mib
from _mps import active_gpu_selector, defer_termination_signals

import _gpu_sanitizers as _pkg

from .elf_cache import (
    _can_waive_mps_flake,
    _file_sha256,
    _has_gtest_skip,
    _has_sanitizer_error,
    _update_timings,
    _write_cache_marker,
    save_timings,
)
from .job_specs import ShardJob
from .memcheck_sync import SanCaps
from .runner import _kill_proc_group
from .sharding import _effective_shard_timeout, _is_heavy_vram_shard


def _run_phase(
    phase_name: str,
    pending: list[ShardJob],
    max_workers: int,
    headroom_floor_mb: int,
    reserve_mib: int,
    san: str,
    caps: SanCaps,
    rc_w: int,
    rc_launch_count: int,
    rc_sync_limit: int,
    shard_timeout_s: float,
    use_cache: bool,
    timings: dict[str, dict],
    timings_path: str,
    failed: list[str],
    flaky_serial_ok: list[str],
    completed_timings: list[tuple[float, str]],
    *,
    use_mps: bool = True,
    res_db: ResourceStatsDB | None = None,
    completed_jobs: list[CompletedJob] | None = None,
    full: bool = False,
    include_cutlass: bool = False,
) -> None:
    if not pending:
        return
    pending.sort(key=lambda sh: (-sh.est_dt, sh.label))
    t0 = time.monotonic()
    req_mps = use_mps and (os.environ.get("HYDRA3_NO_MPS", "").strip() != "1")
    mps_active = False
    cond = threading.Condition()
    proc_lock = threading.Lock()
    cancel_ev = threading.Event()
    active_procs: set[subprocess.Popen[str]] = set()
    free_slots = list(reversed(range(max_workers)))
    running_map: dict[int, RunningJob] = {}
    solo_map: dict[int, bool] = {}
    inflight = 0
    dirty = 0
    warned_low_headroom = False
    retry_queue: list[tuple[ShardJob, int, float, str, bool]] = []
    nvml_mon = _pkg.NvmlMonitor(active_gpu_selector())
    tot_vram_mb = 0
    init_free_vram_mb = 0
    vram_reserve_mb = 1280
    vram_known_mb = 0
    mps_cap_mb = 0

    def _shard_res_key(sh: ShardJob) -> str:
        return f"{sh.tool}:{sh.label}"

    def _shard_code_sig(sh: ShardJob) -> str:
        return _file_sha256(sh.exe)[:32]

    def _shard_estimate(sh: ShardJob) -> JobEstimate:
        is_heavy = _is_heavy_vram_shard(sh)
        def_vram = 4608 if is_heavy else (1536 if sh.tool == "racecheck" else 1280)
        def_ram = 4096 if is_heavy else (2560 if sh.tool == "racecheck" else 1536)
        if res_db is not None:
            st, edt, eram, evram = res_db.classify_estimate(
                _shard_res_key(sh),
                _shard_code_sig(sh),
                def_ram,
                def_vram,
                default_dt=max(0.5, sh.est_dt),
            )
            if tot_vram_mb > 0:
                evram = min(evram, max(4096, tot_vram_mb - vram_reserve_mb))
            return JobEstimate(
                label=_shard_res_key(sh),
                state=st,
                est_dt=max(edt, sh.est_dt),
                est_ram_mb=eram,
                est_vram_mb=evram,
                exclusive_probe=evram >= 5632 and st != "FRESH",
            )
        return JobEstimate(
            label=_shard_res_key(sh),
            state="COLD",
            est_dt=max(0.5, sh.est_dt),
            est_ram_mb=def_ram,
            est_vram_mb=def_vram,
            exclusive_probe=def_vram >= 5632,
        )

    def kill_all_active(*, mps_live: bool = False) -> None:
        cancel_ev.set()
        deferred_exc: BaseException | None = None
        with defer_termination_signals():
            with proc_lock:
                procs = list(active_procs)
            for p in procs:
                try:
                    _kill_proc_group(p, use_mps=mps_live, reap_timeout_s=5.0)
                except BaseException as exc:  # noqa: BLE001
                    if deferred_exc is None:
                        deferred_exc = exc
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(p.pid, signal.SIGKILL)
                    with suppress(OSError):
                        p.kill()
                    with suppress(OSError, subprocess.TimeoutExpired):
                        p.wait(timeout=5.0)
        if deferred_exc is not None:
            raise deferred_exc

    def record_pass(
        sh: ShardJob,
        name: str,
        dt: float,
        *,
        write_cache: bool = True,
        ram_mb: int = 0,
        vram_mb: int = 0,
        solo: bool = False,
    ) -> None:
        nonlocal dirty
        if write_cache and use_cache and sh.cache_paths:
            meta = {"job": name, "dt": round(dt, 2), "ram_mb": ram_mb, "vram_mb": vram_mb}
            for cpath in sh.cache_paths:
                with suppress(OSError):
                    _write_cache_marker(cpath, meta)
        _update_timings(timings, sh, dt)
        if res_db is not None and write_cache:
            alert = res_db.record_result(
                _shard_res_key(sh), _shard_code_sig(sh), dt, ram_mb, vram_mb, solo=solo
            )
            if alert:
                print(f"[TELEMETRY] {alert}", flush=True)
        dirty += 1
        if dirty >= 15:
            with suppress(OSError):
                save_timings(timings_path, timings)
            if res_db is not None:
                with suppress(OSError):
                    res_db.save()
            dirty = 0
        completed_timings.append((dt, name))
        if completed_jobs is not None:
            completed_jobs.append(CompletedJob(label=name, dt=dt, ram_mb=ram_mb, vram_mb=vram_mb))
        print(f"[PASS {dt:.1f}s] {name}", flush=True)

    def worker(slot_id: int, shard: ShardJob, est: JobEstimate) -> None:
        nonlocal inflight
        name = f"{shard.tool}:{shard.label}"
        eff_timeout = _effective_shard_timeout(shard, shard_timeout_s)
        recorded = False

        def _on_spawn(pgid: int) -> None:
            with cond:
                if (rj := running_map.get(slot_id)) is not None:
                    rj.pgid = pgid
                cond.notify_all()

        try:
            sh, rc, dt, out, peak_ram, peak_vram = _pkg.run_shard(
                slot_id,
                shard,
                san,
                caps,
                rc_w,
                rc_launch_count,
                rc_sync_limit,
                eff_timeout,
                show_backtrace=False,
                disable_mps=not mps_active,
                active_procs=active_procs,
                proc_lock=proc_lock,
                nvml_mon=nvml_mon,
                mps_mem_limit_mb=mps_cap_mb if (mps_active and mps_cap_mb > 0) else None,
                full=full,
                include_cutlass=include_cutlass,
                on_spawn=_on_spawn,
                cancel_ev=cancel_ev,
            )
            name = f"{sh.tool}:{sh.label}"
            with cond:
                was_solo = solo_map.get(slot_id, False)
                had_san_err = _has_sanitizer_error(out)
                if cancel_ev.is_set() and rc == 130:
                    failed.append(name)
                elif rc == 0 and not had_san_err:
                    if _has_gtest_skip(out):
                        record_pass(
                            sh,
                            f"{name} [skipped; uncached]",
                            dt,
                            write_cache=False,
                            ram_mb=peak_ram,
                            vram_mb=peak_vram,
                            solo=was_solo,
                        )
                    else:
                        record_pass(
                            sh,
                            name,
                            dt,
                            write_cache=True,
                            ram_mb=peak_ram,
                            vram_mb=peak_vram,
                            solo=was_solo,
                        )
                elif rc == 124:
                    # Never retry timeouts as flaky passes; fail fast with captured output.
                    failed.append(name)
                    print(
                        f"=== BEGIN TIMEOUT LOG: {name} ===\n{out.rstrip()}\n"
                        f"=== END TIMEOUT LOG: {name} ===",
                        file=sys.stderr,
                    )
                    print(
                        f"[FAIL {dt:.1f}s] {name} (exit=124 timeout; not retried)",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    can_waive, _ = _can_waive_mps_flake(
                        sh, rc, out, use_mps=mps_active, had_san_err=had_san_err
                    )
                    diagnostic_only = not can_waive
                    retry_queue.append((sh, rc, dt, out, had_san_err))
                    tag = (
                        "diagnostic-only serial backtrace capture (will fail gate even if retry exits 0)"
                        if diagnostic_only
                        else "queuing serial full-backtrace retry (will NOT be cached)"
                    )
                    print(
                        f"[RETRY {dt:.1f}s] {name} (exit={rc}, {tag})",
                        file=sys.stderr,
                        flush=True,
                    )
                recorded = True
        finally:
            tb = "" if recorded else traceback.format_exc()
            with cond:
                if not recorded:
                    failed.append(name)
                inflight -= 1
                running_map.pop(slot_id, None)
                solo_map.pop(slot_id, None)
                free_slots.append(slot_id)
                cond.notify_all()
            if not recorded:
                if tb and tb.strip() != "NoneType: None":
                    print(
                        f"=== BEGIN EXCEPTION: {name} ===\n{tb.rstrip()}\n"
                        f"=== END EXCEPTION: {name} ===",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(f"[FAIL exc] {name}", file=sys.stderr, flush=True)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    sigterm_installed = False
    with suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
        sigterm_installed = True

    try:
        nvml_mon.start()
        tot_vram_mb, init_free_vram_mb, _ = nvml_mon.poll_once()
        vram_known_mb = max(init_free_vram_mb, tot_vram_mb)
        phase_ctx = _pkg.mps_session() if req_mps else nullcontext()
        with phase_ctx:
            mps_active = req_mps and bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
            mps_cap_mb = (
                max(3072, min(9216, vram_known_mb - 1536))
                if (mps_active and vram_known_mb > 0)
                else 0
            )
            print(
                f"[compute-sanitizer] phase {phase_name}: {len(pending)} shards "
                f"(workers={max_workers}, mps={int(mps_active)})",
                flush=True,
            )
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    try:
                        with cond:
                            while pending or inflight > 0:
                                launched = False
                                while free_slots and pending:
                                    if nvml_mon.last_free_vram_mb is not None:
                                        live_free_vram = nvml_mon.last_free_vram_mb
                                    elif tot_vram_mb > 0:
                                        live_free_vram = init_free_vram_mb
                                    else:
                                        live_free_vram = 8192
                                    live_ram_hd = read_effective_headroom_mib(reserve_mib)
                                    running_list = list(running_map.values())
                                    for rj in running_list:
                                        if rj.pgid > 0:
                                            rj.cur_ram_mb, rj.cur_vram_mb = nvml_mon.job_usage_mb(
                                                rj.pgid
                                            )
                                    cand_ests = [_shard_estimate(sh) for sh in pending]
                                    ram_floor_eff = max(1024, headroom_floor_mb)
                                    pick_idx = pick_admissible_index(
                                        cand_ests,
                                        live_free_vram,
                                        live_ram_hd,
                                        running_list,
                                        vram_reserve_mb=vram_reserve_mb,
                                        ram_floor_mb=ram_floor_eff,
                                        max_cold_gpu=max_workers,
                                    )
                                    if inflight == 0 and (
                                        pick_idx is None
                                        or live_free_vram < max(2048, vram_reserve_mb)
                                        or live_ram_hd < ram_floor_eff
                                    ):
                                        if not warned_low_headroom:
                                            warned_low_headroom = True
                                            print(
                                                f"[compute-sanitizer] WARNING: phase {phase_name} low "
                                                f"headroom (free_vram={live_free_vram}MiB, "
                                                f"ram_hd={live_ram_hd}MiB); admitting solo head "
                                                f"{cand_ests[0].label} to prevent deadlock",
                                                file=sys.stderr,
                                                flush=True,
                                            )
                                        if pick_idx is None:
                                            pick_idx = 0
                                    if pick_idx is None:
                                        break
                                    sh = pending.pop(pick_idx)
                                    est = cand_ests[pick_idx]
                                    slot_id = free_slots.pop()
                                    inflight += 1
                                    running_map[slot_id] = RunningJob(
                                        label=est.label,
                                        est_dt=est.est_dt,
                                        est_ram_mb=est.est_ram_mb,
                                        est_vram_mb=est.est_vram_mb,
                                        start_t=time.monotonic(),
                                        state=est.state,
                                        exclusive_probe=est.exclusive_probe,
                                        pgid=0,
                                    )
                                    solo_map[slot_id] = len(running_map) == 1
                                    if len(running_map) > 1:
                                        for k in solo_map:
                                            solo_map[k] = False
                                    launched = True
                                    pool.submit(worker, slot_id, sh, est)
                                if not pending and inflight == 0:
                                    break
                                if not launched:
                                    cond.wait(timeout=1.5)
                    except BaseException:
                        # Children run in separate process groups (start_new_session=True), so SIGINT/SIGTERM
                        # only interrupts the main thread; explicitly reap active sanitizer groups first.
                        kill_all_active(mps_live=mps_active)
                        raise
            finally:
                if cancel_ev.is_set():
                    kill_all_active(mps_live=mps_active)

        # Serial non-MPS verification & full backtrace capture for any failed shard.
        # Parallel stdout/stderr is ALWAYS preserved; serial retries NEVER write persistent cache
        # markers, and we NEVER waive a serial pass when the parallel failure ran non-MPS, died
        # from a signal/crash (rc1 < 0 or rc1 >= 128), printed a GTest [  FAILED  ] assertion,
        # failed a non-GTest binary without an explicit MPS init/transport marker (or with any
        # MISMATCH/FAIL/ERROR token), or reported any compute-sanitizer finding.
        try:
            for sh, rc1, dt1, out1, had_san_err in retry_queue:
                retry_timeout = _effective_shard_timeout(sh, shard_timeout_s)
                sh2, rc2, dt2, out2, peak_ram2, peak_vram2 = _pkg.run_shard(
                    0,
                    sh,
                    san,
                    caps,
                    rc_w,
                    rc_launch_count,
                    rc_sync_limit,
                    retry_timeout,
                    show_backtrace=True,
                    disable_mps=True,
                    active_procs=active_procs,
                    proc_lock=proc_lock,
                    nvml_mon=nvml_mon,
                    full=full,
                    include_cutlass=include_cutlass,
                    cancel_ev=cancel_ev,
                )
                name2 = f"{sh2.tool}:{sh2.label}"
                had_san_err2 = _has_sanitizer_error(out2)
                can_waive_mps_flake, reasons = _can_waive_mps_flake(
                    sh2, rc1, out1, use_mps=mps_active, had_san_err=had_san_err
                )
                if rc2 == 0 and not had_san_err2 and can_waive_mps_flake:
                    flaky_serial_ok.append(name2)
                    if out1.strip():
                        print(
                            f"=== BEGIN PARALLEL FAILURE LOG (serial retry passed; NOT cached): "
                            f"{name2} (parallel exit={rc1}, {dt1:.1f}s) ===\n"
                            f"{out1.rstrip()}\n"
                            f"=== END PARALLEL FAILURE LOG: {name2} ===",
                            file=sys.stderr,
                        )
                    skip_tag = "; skipped" if _has_gtest_skip(out2) else ""
                    record_pass(
                        sh2,
                        f"{name2} [flaky-serial-ok{skip_tag}; uncached]",
                        dt2,
                        write_cache=False,
                        ram_mb=peak_ram2,
                        vram_mb=peak_vram2,
                        solo=True,
                    )
                elif rc2 == 0 and not had_san_err2:
                    reason_tag = "+".join(reasons) or "unwaivable"
                    failed.append(f"{name2}[flaky-{reason_tag}]")
                    print(
                        f"=== BEGIN PARALLEL FAILURE LOG (non-deterministic {reason_tag}; "
                        f"serial retry exited 0): {name2} (parallel exit={rc1}, {dt1:.1f}s) ===\n"
                        f"{out1.rstrip()}\n"
                        f"=== END PARALLEL FAILURE LOG: {name2} ===",
                        file=sys.stderr,
                    )
                    print(
                        f"[FAIL-FLAKY {dt2:.1f}s] {name2} "
                        f"(parallel exit={rc1} [{reason_tag}]; serial retry exited 0 — "
                        "NOT cached, failing gate)",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    failed.append(name2)
                    if out1.strip() and out1.strip() != out2.strip():
                        print(
                            f"=== BEGIN PARALLEL LOG: {name2} (exit={rc1}, {dt1:.1f}s) ===\n"
                            f"{out1.rstrip()}\n=== END PARALLEL LOG: {name2} ===",
                            file=sys.stderr,
                        )
                    print(
                        f"=== BEGIN SERIAL LOG: {name2} (exit={rc2}, {dt2:.1f}s) ===\n"
                        f"{out2.rstrip()}\n=== END SERIAL LOG: {name2} ===",
                        file=sys.stderr,
                    )
                    san_note = ", sanitizer-error-on-rc0" if (rc2 == 0 and had_san_err2) else ""
                    print(
                        f"[FAIL {dt2:.1f}s] {name2} (exit={rc2}, parallel_exit={rc1}{san_note})",
                        file=sys.stderr,
                        flush=True,
                    )
        except BaseException:
            kill_all_active(mps_live=False)
            raise
    finally:
        try:
            try:
                kill_all_active(mps_live=False)
            finally:
                nvml_mon.close()
            with suppress(OSError):
                save_timings(timings_path, timings)
            if res_db is not None:
                with suppress(OSError):
                    res_db.save()
        finally:
            if sigterm_installed:
                with suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, prev_sigterm)
    print(
        f"[compute-sanitizer] phase {phase_name} done in {time.monotonic() - t0:.1f}s", flush=True
    )
