#!/usr/bin/env python3
"""Run ctest in parallel under CUDA MPS inside a live-RAM-calibrated systemd user scope.

Supports exact compiler-dependency affected-only testing via `--affected [GIT_REF]` (or
`HYDRA3_AFFECTED=1|<ref>`), which resolves affected binaries from Git diff + Ninja's
`.ninja_deps`/`build.ninja` graph, builds only those targets when `--build` is passed, and
fails safe to the full suite on build-config, asset, harness, or unindexed header changes.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import suppress

from _affected_tests import (
    build_ctest_regex,
    compute_effective_affected_ref,
    find_repo_root,
    resolve_affected_ctests,
)
from _gpu_sched import CompletedJob, format_resource_hog_summary, read_cgroup_memory_peak_mb
from _mem_guard import ensure_mem_guarded_scope
from _mps import (
    apply_fast_cuda_env,
    defer_termination_signals,
    mps_session,
    mps_terminate_client_tree,
)

_COST_EMA_MAX_N = 5


def _build_targets(build_dir: str, targets: list[str] | None, jobs: int) -> int:
    if not os.path.isfile(os.path.join(build_dir, "build.ninja")):
        print(
            f"ERROR: {build_dir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2
    if targets is None:
        cmd = ["cmake", "--build", build_dir, "-j", str(max(1, jobs))]
    elif not targets:
        return 0
    else:
        cmd = ["ninja", "-C", build_dir, "-j", str(max(1, jobs)), *targets]
    return subprocess.run(cmd, check=False).returncode


def _extract_user_regex(extra: list[str]) -> tuple[list[str], str | None]:
    """Pop any `-R` / `--tests-regex` from forwarded CTest args so `--affected` can intersect it."""
    rest: list[str] = []
    user_rx: str | None = None
    idx = 0
    while idx < len(extra):
        tok = extra[idx]
        if tok in ("-R", "--tests-regex") and idx + 1 < len(extra):
            user_rx = extra[idx + 1]
            idx += 2
            continue
        if tok.startswith("--tests-regex="):
            user_rx = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok.startswith("-R") and len(tok) > 2:
            user_rx = tok[2:]
            idx += 1
            continue
        rest.append(tok)
        idx += 1
    return rest, user_rx


def _extract_user_junit(extra: list[str]) -> str | None:
    for idx, tok in enumerate(extra):
        if tok == "--output-junit" and idx + 1 < len(extra):
            return extra[idx + 1]
        if tok.startswith("--output-junit="):
            return tok.split("=", 1)[1]
    return None


def _read_ctest_cost_data(path: str) -> tuple[dict[str, tuple[int, float]], list[str]]:
    """Read `CTestCostData.txt` into `(costs_by_name, tail_lines_after_sep)`."""
    costs: dict[str, tuple[int, float]] = {}
    tail: list[str] = []
    if not os.path.isfile(path):
        return costs, tail
    in_tail = False
    with suppress(OSError), open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if line == "---":
                in_tail = True
                continue
            if in_tail:
                if line:
                    tail.append(line)
                continue
            parts = line.rsplit(None, 2)
            if len(parts) == 3:
                with suppress(ValueError):
                    costs[parts[0]] = (int(parts[1]), float(parts[2]))
    return costs, tail


def _parse_junit_durations(junit_path: str) -> list[tuple[str, float]]:
    """Parse exact `(test_name, duration_s)` pairs from CTest 4.5.1 `--output-junit` XML."""
    out: list[tuple[str, float]] = []
    if not junit_path or not os.path.isfile(junit_path):
        return out
    try:
        root = ET.parse(junit_path).getroot()
    except (OSError, ET.ParseError):
        return out
    for tc in root.iter("testcase"):
        name = (tc.attrib.get("name") or "").strip()
        if not name or tc.attrib.get("status", "").lower() == "notrun":
            continue
        raw_t = tc.attrib.get("time", "")
        with suppress(ValueError):
            dt = max(0.0, float(raw_t))
            out.append((name, dt))
    return out


def _update_bounded_ctest_cost_data(
    cost_path: str,
    prev_costs: dict[str, tuple[int, float]],
    measured: list[tuple[str, float]],
) -> None:
    """Rewrite `CTestCostData.txt` with bounded-EMA costs (n <= 5), healing poisoned history."""
    if not measured:
        return
    post_costs, tail = _read_ctest_cost_data(cost_path)
    merged: dict[str, tuple[int, float]] = dict(post_costs)
    for name, meas_dt in measured:
        prev = prev_costs.get(name)
        if prev is None or prev[0] <= 0 or prev[0] > _COST_EMA_MAX_N:
            # First observation (n<=0) or legacy poisoned cumulative count (e.g. n=71..307).
            merged[name] = (1, round(meas_dt, 6))
        else:
            prev_n, prev_avg = prev
            ema = 0.30 * prev_avg + 0.70 * meas_dt
            merged[name] = (min(prev_n + 1, _COST_EMA_MAX_N), round(ema, 6))

    parent = os.path.dirname(os.path.abspath(cost_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_cost_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for name, (cnt, avg) in merged.items():
                f.write(f"{name} {cnt} {avg:g}\n")
            f.write("---\n")
            for failed_name in tail:
                f.write(f"{failed_name}\n")
        os.replace(tmp, cost_path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _pgid_has_live_procs(pgid: int) -> bool:
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_proc_group(
    proc: subprocess.Popen[bytes], *, use_mps: bool, grace_s: float = 1.5
) -> None:
    """Terminate an entire ctest process group cleanly before releasing any MPS lease."""
    pgid = proc.pid
    caught_sig: BaseException | None = None
    try:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + max(0.0, grace_s)
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _pgid_has_live_procs(pgid):
                return
            time.sleep(0.05)
    except (KeyboardInterrupt, SystemExit) as exc:
        caught_sig = exc
    finally:
        with defer_termination_signals():
            if proc.poll() is None or _pgid_has_live_procs(pgid):
                try:
                    if use_mps:
                        with suppress(OSError, ValueError):
                            mps_terminate_client_tree(pgid)
                finally:
                    if proc.poll() is None or _pgid_has_live_procs(pgid):
                        with suppress(ProcessLookupError, PermissionError, OSError):
                            os.killpg(pgid, signal.SIGKILL)
                        with suppress(OSError):
                            proc.kill()
                    with suppress(OSError, subprocess.TimeoutExpired):
                        proc.wait(timeout=5.0)
                    # Wait briefly for kernel teardown of reparented SIGKILL'd grandchildren
                    # before returning and releasing any active MPS lease.
                    kill_deadline = time.monotonic() + 1.0
                    while _pgid_has_live_procs(pgid) and time.monotonic() < kill_deadline:
                        time.sleep(0.01)
    if caught_sig is not None:
        raise caught_sig


def _run_ctest_in_group(cmd: list[str], *, cwd: str) -> int:
    """Run `ctest` in its own session/pgid and reap the entire group on interrupt/SIGTERM."""
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    with suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, start_new_session=True)
        try:
            rc = proc.wait()
        except BaseException:
            use_mps = bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
            _terminate_proc_group(proc, use_mps=use_mps)
            raise
        if _pgid_has_live_procs(proc.pid):
            use_mps = bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
            _terminate_proc_group(proc, use_mps=use_mps, grace_s=0.5)
        return rc
    finally:
        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, prev_sigterm)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ctest in parallel under CUDA MPS.")
    ap.add_argument("build_dir")
    ap.add_argument("resource_spec_file")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 8)
    ap.add_argument(
        "--build",
        action="store_true",
        help="Build test targets (or only affected targets with --affected) before running ctest",
    )
    ap.add_argument(
        "--affected",
        nargs="?",
        const="auto",
        default=None,
        metavar="GIT_REF",
        help="Run only CTests affected by current git diff (or diff vs GIT_REF)",
    )
    raw_argv = [arg for arg in sys.argv[1:] if arg != "--"]
    args, extra = ap.parse_known_args(raw_argv)
    ensure_mem_guarded_scope(sys.argv, label="test-fast")

    bdir = os.path.abspath(args.build_dir)
    affected_ref = args.affected
    if affected_ref is None:
        env_aff = os.environ.get("HYDRA3_AFFECTED", "").strip()
        if env_aff and env_aff.lower() not in ("0", "false", "no", "off"):
            affected_ref = env_aff

    ctest_extra = list(extra)
    if affected_ref is not None:
        repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
        raw_ref = None if affected_ref == "auto" else affected_ref
        eff_ref, force_full, drift_reason = compute_effective_affected_ref(repo, bdir, raw_ref)
        plan = resolve_affected_ctests(
            repo,
            bdir,
            raw_ref,
            auto_rebuild_rust=args.build,
        )
        run_all = force_full or plan.run_all
        plan_reason = drift_reason if (force_full and not plan.run_all) else plan.reason
        print(
            f"[test-fast] affected ({plan.diff_label}, {len(plan.changed_files)} changed): "
            f"{plan_reason}",
            flush=True,
        )
        if args.build:
            targets = None if run_all else sorted(plan.affected_bins)
            rc = _build_targets(bdir, targets, args.jobs)
            if rc != 0:
                return rc
            if not run_all and targets:
                # Re-resolve using pre-build eff_ref so Ninja overwriting build_info_gen.cpp
                # to HEAD never drops unbuilt commits while still picking up new header deps.
                plan2 = resolve_affected_ctests(
                    repo,
                    bdir,
                    eff_ref,
                    auto_rebuild_rust=False,
                    allow_comment_only_skip=not plan.dirty_diff_mismatch,
                )
                if plan2.run_all:
                    rc = _build_targets(bdir, None, args.jobs)
                    if rc != 0:
                        return rc
                    plan = plan2
                    run_all = True
                else:
                    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
                    if extra_bins:
                        rc = _build_targets(bdir, extra_bins, args.jobs)
                        if rc != 0:
                            return rc
                    plan = plan2
        if not run_all:
            ctest_extra, user_rx = _extract_user_regex(ctest_extra)
            selected = list(plan.affected_ctests)
            if user_rx is not None:
                try:
                    compiled = re.compile(user_rx)
                except re.error as exc:
                    print(
                        f"ERROR: [test-fast] invalid -R regex {user_rx!r}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 2
                selected = [name for name in selected if compiled.search(name)]
            if not selected:
                if user_rx is not None:
                    print(
                        f"ERROR: [test-fast] -R {user_rx!r} matched 0 affected CTests "
                        f"(out of {len(plan.affected_ctests)} affected)",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 8
                extra_suites: list[str] = []
                if plan.affected_script_tests:
                    extra_suites.append("pixi run test-scripts")
                if plan.affected_tpu_tests or plan.affected_tpu_host:
                    extra_suites.append("pixi run test-tpu")
                if extra_suites:
                    print(
                        "[test-fast] 0 CTests affected by diff "
                        f"(non-CTest checks affected: {', '.join(extra_suites)}; "
                        "run `pixi run check-all --affected`).",
                        flush=True,
                    )
                else:
                    print("[test-fast] 0 CTests affected by diff — skipping cleanly.", flush=True)
                return 0
            if user_rx is not None or len(selected) < plan.total_ctests:
                ctest_extra.extend(["-R", build_ctest_regex(selected)])
    elif args.build:
        rc = _build_targets(bdir, None, args.jobs)
        if rc != 0:
            return rc

    if not any(tok == "--no-tests" or tok.startswith("--no-tests=") for tok in ctest_extra):
        ctest_extra.append("--no-tests=error")

    cost_dir = os.path.join(bdir, "Testing", "Temporary")
    cost_path = os.path.join(cost_dir, "CTestCostData.txt")
    prev_costs, _ = _read_ctest_cost_data(cost_path)

    user_junit = _extract_user_junit(ctest_extra)
    tmp_junit: str | None = None
    if user_junit is None:
        os.makedirs(cost_dir, exist_ok=True)
        fd, tmp_junit = tempfile.mkstemp(dir=cost_dir, prefix=".hydra3_junit_", suffix=".xml")
        os.close(fd)
        junit_path = tmp_junit
        ctest_extra.extend(["--output-junit", junit_path])
    else:
        junit_path = user_junit if os.path.isabs(user_junit) else os.path.join(bdir, user_junit)

    # Lossless cold-start acceleration for short-lived GPU test processes:
    # skip 144-launch/192-MiB cold SM120 cuBLASLt autotune sweeps and use fast cuBLAS probes.
    apply_fast_cuda_env(os.environ)
    os.environ.setdefault("HYDRA3_DISABLE_LT_AUTOTUNE", "1")
    os.environ.setdefault("HYDRA3_CUBLAS_FAST_PROBE", "1")
    cmd = [
        "ctest",
        "--output-on-failure",
        "--progress",
        "-j",
        str(max(1, args.jobs)),
        "--resource-spec-file",
        os.path.abspath(args.resource_spec_file),
        *ctest_extra,
    ]
    t0 = time.monotonic()
    try:
        with mps_session():
            rc = _run_ctest_in_group(cmd, cwd=bdir)
        wall_s = time.monotonic() - t0
        measured = _parse_junit_durations(junit_path)
        if measured:
            with suppress(OSError):
                _update_bounded_ctest_cost_data(cost_path, prev_costs, measured)
            if len(measured) >= 3:
                sum_dt = sum(dt for _, dt in measured)
                par = sum_dt / max(wall_s, 1e-6)
                peak_ram = read_cgroup_memory_peak_mb()
                ram_note = f"  scope_peak_ram={peak_ram:,} MiB" if peak_ram else ""
                hdr = f"tests={len(measured)}  sum={sum_dt:.1f}s  wall={wall_s:.1f}s  par={par:.1f}x{ram_note}"
                jobs = [CompletedJob(label=name, dt=dt) for name, dt in measured]
                print(
                    format_resource_hog_summary(
                        jobs, prefix="[test-fast]", top_k=5, header_stats=hdr
                    ),
                    flush=True,
                )
        return (128 + (-rc)) if rc < 0 else rc
    finally:
        if tmp_junit is not None:
            with suppress(OSError):
                os.unlink(tmp_junit)


if __name__ == "__main__":
    raise SystemExit(main())
