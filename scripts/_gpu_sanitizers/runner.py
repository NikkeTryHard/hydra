"""Sanitizer process execution, termination, and Ninja build helpers."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import suppress

from _gpu_sched import NvmlMonitor
from _mps import (
    apply_fast_cuda_env,
    apply_mps_mem_limit,
    defer_termination_signals,
    strip_mps_env,
)

import _gpu_sanitizers as _pkg

from .job_specs import BaseJob, ShardJob, _rel_bin
from .memcheck_sync import (
    COMMON,
    SanCaps,
    _cmake_caches_compatible_for_memcheck,
    _effective_rc_kns,
    _tracks_stream_ordered_races,
)


def _build_san_cmd(
    slot_id: int,
    shard: ShardJob,
    san: str,
    caps: SanCaps,
    rc_w: int,
    rc_launch_count: int,
    rc_sync_limit: int,
    show_backtrace: bool,
    use_uds: bool,
    *,
    full: bool = False,
    include_cutlass: bool = False,
) -> list[str]:
    rc_kns = _effective_rc_kns(caps, include_cutlass=include_cutlass)
    tflags: list[str]
    if shard.tool == "racecheck":
        tflags = [*rc_kns, "--racecheck-num-workers", str(rc_w)]
        if rc_launch_count > 0:
            tflags.extend(["--launch-count", str(rc_launch_count)])
        if caps.has_force_sync_limit and rc_sync_limit > 0:
            tflags.extend(["--force-synchronization-limit", str(rc_sync_limit)])
    else:
        tflags = ["--tool", shard.tool]
        if shard.tool == "synccheck" or (shard.tool == "initcheck" and not full):
            # CUDA 13.5 --initcheck-track-filtered-global-memory=yes (default) tracks vendor
            # cuBLAS writes while skipping read-checking inside cuBLAS/cuBLASLt kernels on default
            # runs; --full disables kernel-name filtering on initcheck to check cuBLAS GEMM inputs.
            tflags.extend(rc_kns[3:])
        if (
            shard.tool == "memcheck"
            and caps.has_track_stream_ordered_races
            and not _tracks_stream_ordered_races(shard.tool, shard.exe, caps)
        ):
            tflags.extend(["--track-stream-ordered-races", "no"])

    extra_common: list[str] = [
        "--demangle",
        "full" if show_backtrace else "no",
        "--print-limit",
        "100" if show_backtrace else "5",
        "--launch-timeout",
        "30",
    ]
    if caps.has_show_backtrace:
        extra_common.extend(["--show-backtrace", "yes" if show_backtrace else "no"])
    if caps.has_check_warpgroup_mma and not caps.is_hopper:
        extra_common.extend(["--check-warpgroup-mma", "no"])
    if full and caps.has_check_tensor_ops:
        extra_common.extend(["--check-tensor-ops", "yes"])

    port_flags = [] if use_uds else ["--port", str(49200 + slot_id * 32)]
    return [san, *port_flags, *COMMON, *extra_common, *tflags, shard.exe, *shard.args]


def _kill_proc_group(
    proc: subprocess.Popen[str], *, use_mps: bool = False, reap_timeout_s: float = 0.0
) -> None:
    with defer_termination_signals():
        try:
            if use_mps:
                with suppress(OSError, ValueError):
                    _pkg.mps_terminate_client_tree(proc.pid)
        finally:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with suppress(OSError):
                proc.kill()
            if reap_timeout_s > 0.0:
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=reap_timeout_s)


def run_shard(
    slot_id: int,
    shard: ShardJob,
    san: str,
    caps: SanCaps,
    rc_w: int,
    rc_launch_count: int,
    rc_sync_limit: int,
    shard_timeout_s: float = 420.0,
    *,
    show_backtrace: bool = False,
    disable_mps: bool = False,
    active_procs: set[subprocess.Popen[str]] | None = None,
    proc_lock: threading.Lock | None = None,
    nvml_mon: NvmlMonitor | None = None,
    mps_mem_limit_mb: int | None = None,
    full: bool = False,
    include_cutlass: bool = False,
    on_spawn: Callable[[int], None] | None = None,
    cancel_ev: threading.Event | None = None,
) -> tuple[ShardJob, int, float, str, int, int]:
    use_uds = sys.platform.startswith("linux")
    cmd = _build_san_cmd(
        slot_id,
        shard,
        san,
        caps,
        rc_w,
        rc_launch_count,
        rc_sync_limit,
        show_backtrace,
        use_uds,
        full=full,
        include_cutlass=include_cutlass,
    )
    env = {**os.environ, **dict(shard.extra_env)}
    apply_fast_cuda_env(env)
    env.setdefault("HYDRA3_DISABLE_LT_AUTOTUNE", "1")
    env.setdefault("HYDRA3_CUBLAS_FAST_PROBE", "1")
    env.setdefault("NV_COMPUTE_SANITIZER_SHARED_ADDRESSING_SUPPORT", "none")
    if use_uds:
        env["NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE"] = "uds"
    if shard.tool == "racecheck":
        env.setdefault("NV_COMPUTE_SANITIZER_MAX_RACECHECK_HAZARDS", "100000")
        if not caps.is_hopper:
            env.setdefault("NV_COMPUTE_SANITIZER_MAX_RACECHECK_CLUSTER_RECORDS", "0")
    if disable_mps:
        strip_mps_env(env)
        env["HYDRA3_NO_MPS"] = "1"
    elif mps_mem_limit_mb is not None and mps_mem_limit_mb > 0:
        apply_mps_mem_limit(env, mps_mem_limit_mb)

    t0 = time.monotonic()
    if cancel_ev is not None and cancel_ev.is_set():
        return shard, 130, 0.0, "CANCELLED: shutdown requested before launch\n", 0, 0
    timeout_arg = shard_timeout_s if shard_timeout_s > 0.0 else None
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    registered_nvml = False
    if active_procs is not None and proc_lock is not None:
        with proc_lock:
            active_procs.add(proc)
    try:
        if cancel_ev is not None and cancel_ev.is_set():
            _kill_proc_group(proc, use_mps=not disable_mps, reap_timeout_s=5.0)
            return shard, 130, time.monotonic() - t0, "CANCELLED: shutdown requested\n", 0, 0
        if nvml_mon is not None:
            nvml_mon.register_job(proc.pid, f"{shard.tool}:{shard.label}", fast_poll=True)
            registered_nvml = True
        if on_spawn is not None:
            on_spawn(proc.pid)
        out, _ = proc.communicate(timeout=timeout_arg)
        peak_ram, peak_vram = (
            nvml_mon.unregister_job(proc.pid)
            if (nvml_mon is not None and registered_nvml)
            else (0, 0)
        )
        registered_nvml = False
        return shard, proc.returncode, time.monotonic() - t0, out or "", peak_ram, peak_vram
    except subprocess.TimeoutExpired:
        # Cleanly terminate MPS client before SIGKILL so timed-out shards never poison MPS.
        _kill_proc_group(proc, use_mps=not disable_mps)
        raw_out = ""
        with suppress(subprocess.TimeoutExpired, OSError):
            raw_out, _ = proc.communicate(timeout=10.0)
        peak_ram, peak_vram = (
            nvml_mon.unregister_job(proc.pid)
            if (nvml_mon is not None and registered_nvml)
            else (0, 0)
        )
        registered_nvml = False
        msg = f"{raw_out}\nTIMEOUT: shard exceeded {shard_timeout_s:.0f}s limit\n"
        return shard, 124, time.monotonic() - t0, msg, peak_ram, peak_vram
    except BaseException:
        _kill_proc_group(proc, use_mps=not disable_mps, reap_timeout_s=5.0)
        if nvml_mon is not None and registered_nvml:
            nvml_mon.unregister_job(proc.pid)
            registered_nvml = False
        raise
    finally:
        if nvml_mon is not None and registered_nvml:
            nvml_mon.unregister_job(proc.pid)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.discard(proc)


def _build_ninja_bins(bdir: str, rel_bins: list[str], jobs: int) -> int:
    if not rel_bins:
        return 0
    if not os.path.isfile(os.path.join(bdir, "build.ninja")):
        print(
            f"ERROR: {bdir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2
    cmd = ["ninja", "-C", bdir, "-j", str(max(1, jobs)), *sorted(set(rel_bins))]
    return subprocess.run(cmd, check=False).returncode


_NINJA_BENIGN_LINE_RE = re.compile(
    r"(?:"
    r"^ninja:\s*(?:Entering directory|no work to do)"
    r"|\bRe-checking globbed directories\b"
    r"|\.build_info_always\b"
    r"|\bChecking Hydra3 build provenance\b"
    r")",
    re.IGNORECASE,
)
_NINJA_VERIFY_GLOBS_RE = re.compile(r"[ \t]+(?:[^\s$]|\$.)*cmake\.verify_globs\b")


def _ninja_has_pending_work(bdir: str, rel_bins: list[str]) -> bool:
    """Return True if Ninja has any real compile/link/CMake edge pending for rel_bins."""
    if not rel_bins:
        return False
    bn = os.path.join(bdir, "build.ninja")
    if not os.path.isfile(bn):
        return True
    targets = sorted(set(rel_bins))
    tmp_manifest: str | None = None
    try:
        try:
            with open(bn, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except OSError:
            return True
        needs_sanitize = any(
            "cmake.verify_globs" in ln or ".build_info_always" in ln for ln in lines
        )
        if needs_sanitize:
            out_lines: list[str] = []
            skip_indented = False
            has_build_ninja_rule = False
            for ln in lines:
                if skip_indented:
                    if ln.startswith((" ", "\t")):
                        continue
                    skip_indented = False
                if (
                    ln.startswith("build ")
                    and "CUSTOM_COMMAND" in ln
                    and (
                        ".build_info_always" in ln
                        or "build_info_gen.cpp:" in ln
                        or "build_info_gen.cpp |" in ln
                    )
                ):
                    lhs = ln.split(":", 1)[0]
                    out_lines.append(f"{lhs}: phony\n")
                    skip_indented = True
                    continue
                if ln.startswith("build build.ninja") and "RERUN_CMAKE" in ln:
                    has_build_ninja_rule = True
                    out_lines.append(_NINJA_VERIFY_GLOBS_RE.sub("", ln))
                    continue
                out_lines.append(ln)
            with tempfile.NamedTemporaryFile(
                "w", suffix=".ninja", delete=False, encoding="utf-8"
            ) as tf:
                tf.writelines(out_lines)
                tmp_manifest = tf.name
            tgts = (["build.ninja"] if has_build_ninja_rule else []) + targets
            cmd = ["ninja", "-C", bdir, "-f", tmp_manifest, "-n", *tgts]
        else:
            cmd = ["ninja", "-C", bdir, "-n", *targets]
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if p.returncode != 0:
            return True
        out = p.stdout or ""
        if "no work to do" in out.lower():
            return False
        if needs_sanitize:
            return any(
                ln.strip() and not ln.lstrip().startswith("ninja: Entering directory")
                for ln in out.splitlines()
            )
        return any(
            ln.strip() and not _NINJA_BENIGN_LINE_RE.search(ln.strip()) for ln in out.splitlines()
        )
    finally:
        if tmp_manifest is not None:
            with suppress(OSError):
                os.unlink(tmp_manifest)


def _auto_detect_fresh_mc_dir(bdir: str, std_jobs: list[BaseJob]) -> str | None:
    """Use sibling `hydra3-san-memcheck` iff CMakeCache matches and every memcheck binary is fresh."""
    cand = os.path.join(os.path.dirname(os.path.abspath(bdir)), "hydra3-san-memcheck")
    if (
        not os.path.isdir(cand)
        or os.path.realpath(cand) == os.path.realpath(bdir)
        or not _cmake_caches_compatible_for_memcheck(bdir, cand)
    ):
        return None
    mc_rels = sorted({_rel_bin(j.exe, bdir) for j in std_jobs if j.tool == "memcheck"})
    if not mc_rels:
        return None
    older_than_std: list[str] = []
    for rel in mc_rels:
        std_p = os.path.join(bdir, rel)
        mc_p = os.path.join(cand, rel)
        if not (os.path.isfile(std_p) and os.path.isfile(mc_p) and os.access(mc_p, os.X_OK)):
            return None
        try:
            if os.stat(mc_p).st_mtime < os.stat(std_p).st_mtime:
                older_than_std.append(rel)
        except OSError:
            return None
    if older_than_std and _ninja_has_pending_work(cand, older_than_std):
        return None
    return cand
