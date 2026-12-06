#!/usr/bin/env python3
"""Parallel full-verification runner: (static analysis || test-fast), then GPU sanitizers."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from _mps import mps_session


def run_captured(cmd: list[str]) -> tuple[int, float, str]:
    t0 = time.monotonic()
    p = subprocess.run(
        cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return p.returncode, time.monotonic() - t0, p.stdout


def report(name: str, rc: int, dt: float) -> None:
    msg = f"PASS: {name} ({dt:.1f}s)" if rc == 0 else f"FAIL: {name} (exit {rc}, {dt:.1f}s)"
    print(f"[check-all] {msg}", file=sys.stderr if rc else sys.stdout, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run static analysis, test-fast, and GPU sanitizers.")
    ap.add_argument("build_dir")
    ap.add_argument("assets_dir")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()

    here, bdir = os.path.dirname(os.path.abspath(__file__)), os.path.abspath(a.build_dir)
    static_cmd = [
        "cmake",
        "--build",
        bdir,
        "--target",
        "hydra3_cppcheck",
        "cppcheck",
        "hydra3_clang_tidy",
    ]
    fast_cmd = [sys.executable, f"{here}/run_test_fast.py", bdir, f"{bdir}/ctest_resources.json"]
    san_cmd = [
        sys.executable,
        f"{here}/run_gpu_sanitizers.py",
        bdir,
        a.assets_dir,
        *(["--full"] if a.full else []),
    ]

    t0 = time.monotonic()
    with mps_session():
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
