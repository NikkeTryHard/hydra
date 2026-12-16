#!/usr/bin/env python3
"""Parallel full-verification runner: build once, then (static analysis || test-fast), then GPU sanitizers."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from _affected_tests import (
    detect_changed_files,
    find_repo_root,
    rebuild_rust_bc,
    resolve_affected_ctests,
    rust_bc_staleness,
)
from _mem_guard import ensure_mem_guarded_scope


def run_captured(cmd: list[str]) -> tuple[int, float, str]:
    t0 = time.monotonic()
    p = subprocess.run(
        cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return p.returncode, time.monotonic() - t0, p.stdout


def report(name: str, rc: int, dt: float) -> None:
    msg = f"PASS: {name} ({dt:.1f}s)" if rc == 0 else f"FAIL: {name} (exit {rc}, {dt:.1f}s)"
    print(f"[check-all] {msg}", file=sys.stderr if rc else sys.stdout, flush=True)


def _explicit_memcheck_build_dir(bdir: str) -> str | None:
    """Return explicit HYDRA3_MEMCHECK_BUILD_DIR path if configured and distinct from bdir."""
    mc_env = os.environ.get("HYDRA3_MEMCHECK_BUILD_DIR", "").strip()
    if not mc_env or mc_env.lower() in ("0", "off", "no", "false"):
        return None
    mc_bdir = os.path.abspath(mc_env)
    if os.path.realpath(mc_bdir) == os.path.realpath(bdir):
        return None
    return mc_bdir


def _prebuild(bdir: str, affected_ref: str | None, cpus: int) -> int:
    """Build required binaries once upfront so Phase-1 static analysis and tests never race Ninja."""
    if not os.path.isfile(os.path.join(bdir, "build.ninja")):
        print(
            f"ERROR: {bdir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2
    repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    if affected_ref is None:
        changed, _lbl, err = detect_changed_files(repo)
        if not err:
            rust_stale, _reason = rust_bc_staleness(repo, changed)
            if rust_stale:
                rc_rust = rebuild_rust_bc(repo)
                if rc_rust != 0:
                    return rc_rust
        return subprocess.run(["cmake", "--build", bdir, "-j", str(cpus)], check=False).returncode

    ref = None if affected_ref == "auto" else affected_ref
    plan = resolve_affected_ctests(repo, bdir, ref, auto_rebuild_rust=True)
    print(
        f"[check-all] affected ({plan.diff_label}, {len(plan.changed_files)} changed): "
        f"{plan.reason}",
        flush=True,
    )
    if plan.run_all:
        return subprocess.run(["cmake", "--build", bdir, "-j", str(cpus)], check=False).returncode
    targets = sorted(plan.affected_bins)
    if not targets:
        return 0
    rc = subprocess.run(["ninja", "-C", bdir, "-j", str(cpus), *targets], check=False).returncode
    if rc != 0:
        return rc
    plan2 = resolve_affected_ctests(repo, bdir, ref, auto_rebuild_rust=False)
    if plan2.run_all:
        return subprocess.run(["cmake", "--build", bdir, "-j", str(cpus)], check=False).returncode
    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
    if extra_bins:
        return subprocess.run(
            ["ninja", "-C", bdir, "-j", str(cpus), *extra_bins], check=False
        ).returncode
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run static analysis, test-fast, and GPU sanitizers.")
    ap.add_argument("build_dir")
    ap.add_argument("assets_dir")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument(
        "--affected",
        nargs="?",
        const="auto",
        default=None,
        metavar="GIT_REF",
        help="Run only tests & GPU sanitizers affected by current git diff (or diff vs GIT_REF)",
    )
    raw_argv = [arg for arg in sys.argv[1:] if arg != "--"]
    a = ap.parse_args(raw_argv)
    ensure_mem_guarded_scope(sys.argv, label="check-all")

    here, bdir = os.path.dirname(os.path.abspath(__file__)), os.path.abspath(a.build_dir)
    cpus = max(1, os.cpu_count() or 8)
    affected_ref = a.affected
    if affected_ref is None:
        env_aff = os.environ.get("HYDRA3_AFFECTED", "").strip()
        if env_aff and env_aff.lower() not in ("0", "false", "no", "off"):
            affected_ref = env_aff

    t0 = time.monotonic()
    mc_bdir = _explicit_memcheck_build_dir(bdir)
    if a.build:
        print("[check-all] Phase 0: build targets", flush=True)
        rc_build = _prebuild(bdir, affected_ref, cpus)
        report("build", rc_build, time.monotonic() - t0)
        if rc_build != 0:
            return rc_build
        if mc_bdir is not None:
            t_mc = time.monotonic()
            print(
                f"[check-all] Phase 0b: build explicit HYDRA3_MEMCHECK_BUILD_DIR ({mc_bdir})",
                flush=True,
            )
            rc_mc = _prebuild(mc_bdir, affected_ref, cpus)
            report("memcheck-build", rc_mc, time.monotonic() - t_mc)
            if rc_mc != 0:
                return rc_mc

    aff_flags: list[str] = []
    if affected_ref is not None:
        aff_flags = ["--affected"] if affected_ref == "auto" else ["--affected", affected_ref]
    static_cmd = [
        "cmake",
        "--build",
        bdir,
        "--target",
        "hydra3_cppcheck",
        "cppcheck",
        "hydra3_clang_tidy",
    ]
    fast_cmd = [
        sys.executable,
        f"{here}/run_test_fast.py",
        bdir,
        f"{bdir}/ctest_resources.json",
        *aff_flags,
    ]
    san_cmd = [
        sys.executable,
        f"{here}/run_gpu_sanitizers.py",
        bdir,
        a.assets_dir,
        *(["--full"] if a.full else []),
        *aff_flags,
    ]

    print("[check-all] Phase 1: static analysis || test-fast", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_static = pool.submit(run_captured, static_cmd)
        f_fast = pool.submit(run_captured, fast_cmd)
        rc_fast, dt_fast, out_fast = f_fast.result()
        report("test-fast", rc_fast, dt_fast)
        print("[check-all] Phase 2: GPU compute-sanitizer gate", flush=True)
        t_san = time.monotonic()
        rc_san = subprocess.run(san_cmd, check=False).returncode
        dt_san = time.monotonic() - t_san
        report("gpu-sanitizers", rc_san, dt_san)
        rc_static, dt_static, out_static = f_static.result()
        report("static-analysis", rc_static, dt_static)

    for name, rc, out in (
        ("static-analysis", rc_static, out_static),
        ("test-fast", rc_fast, out_fast),
    ):
        if rc != 0:
            print(f"=== FAIL LOG: {name} ===\n{out.rstrip()}\n{'=' * 40}", file=sys.stderr)

    dt = time.monotonic() - t0
    if rc_static or rc_fast or rc_san:
        print(f"FAIL: check-all failed (total {dt:.1f}s)", file=sys.stderr)
        return 1
    print(
        f"OK: check-all passed (static {dt_static:.1f}s, test-fast {dt_fast:.1f}s, "
        f"sanitizers {dt_san:.1f}s, total {dt:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
