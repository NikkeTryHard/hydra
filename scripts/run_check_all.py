#!/usr/bin/env python3
"""Parallel full-verification runner: build once, then (static || tests || scripts || TPU CPU), then GPU sanitizers."""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from _affected_tests import (
    TPU_CPU_CORE_TESTS,
    detect_changed_files,
    find_repo_root,
    rebuild_rust_bc,
    resolve_affected_ctests,
    resolve_affected_non_ctest,
    rust_bc_staleness,
)
from _mem_guard import ensure_mem_guarded_scope


def run_captured(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, float, str]:
    t0 = time.monotonic()
    p = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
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


def _tpu_cpu_env(repo: str) -> dict[str, str]:
    env = {**os.environ}
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    tpu_root = os.path.join(repo, "hydra3_tpu")
    old_pp = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = f"{tpu_root}:{old_pp}" if old_pp else tpu_root
    return env


def _find_tpu_python(repo: str) -> str | None:
    """Locate a Python 3.12+ interpreter with both `jax` and `safetensors` installed."""
    candidates: list[str] = []
    env_py = os.environ.get("HYDRA3_TPU_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    candidates.append(os.path.expanduser("~/.pyenv/versions/3.12.13/bin/python3"))
    candidates.extend(
        sorted(glob.glob(os.path.expanduser("~/.pyenv/versions/3.12.*/bin/python3")), reverse=True)
    )
    py312 = shutil.which("python3.12")
    if py312:
        candidates.append(py312)
    candidates.append(sys.executable)

    probe_env = _tpu_cpu_env(repo)
    seen: set[str] = set()
    for cand in candidates:
        if not cand or not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            continue
        real = os.path.realpath(cand)
        if real in seen:
            continue
        seen.add(real)
        probe = subprocess.run(
            [cand, "-c", "import jax, safetensors"],
            env=probe_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return cand
    return None


def _has_mahcu_tpu_ext(tpu_py: str, env: dict[str, str]) -> bool:
    probe = subprocess.run(
        [tpu_py, "-c", "import _mahcu_tpu_ext"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return probe.returncode == 0


def _find_tpu_host_bin(repo: str, bdir: str) -> str | None:
    env_bin = os.environ.get("HYDRA3_TPU_HOST_BIN", "").strip()
    candidates = [
        env_bin,
        os.path.join(repo, "build", "hydra3-tpu", "test_mahcu_tpu_host"),
        os.path.join(repo, "hydra3_tpu", "cpp", "build", "test_mahcu_tpu_host"),
        os.path.join(bdir, "test_mahcu_tpu_host"),
        os.path.join(bdir, "hydra3_tpu", "test_mahcu_tpu_host"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _run_script_tests(repo: str) -> tuple[int, float, str]:
    """Run CPU-only Python script unit tests (`pytest -q scripts/cluster`)."""
    pytest_bin = shutil.which("pytest")
    cmd = (
        [pytest_bin, "-q", "scripts/cluster"]
        if pytest_bin
        else [sys.executable, "-m", "pytest", "-q", "scripts/cluster"]
    )
    return run_captured(cmd, cwd=repo)


def _run_tpu_python_tests(
    repo: str,
    tests: Sequence[str],
    *,
    require_tpu: bool,
) -> tuple[int, float, str]:
    """Run CPU-only TPU Python test scripts under `JAX_PLATFORMS=cpu` & `CUDA_VISIBLE_DEVICES=''`."""
    t0 = time.monotonic()
    tpu_py = _find_tpu_python(repo)
    if tpu_py is None:
        msg = (
            "no Python 3.12 environment with `jax` + `safetensors` found "
            "(checked HYDRA3_TPU_PYTHON, ~/.pyenv/versions/3.12.*, python3.12, current python)"
        )
        if require_tpu:
            return 2, time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
        print(
            f"WARN: [check-all] skipping CPU TPU Python suite: {msg}", file=sys.stderr, flush=True
        )
        return 0, time.monotonic() - t0, f"WARN: skipped CPU TPU Python suite ({msg})\n"

    env = _tpu_cpu_env(repo)
    has_ext = _has_mahcu_tpu_ext(tpu_py, env)
    selected = [rel for rel in tests if os.path.isfile(os.path.join(repo, rel))]
    if has_ext and "hydra3_tpu/tests/test_wave9_vr1_bet12.py" not in selected:
        w9 = "hydra3_tpu/tests/test_wave9_vr1_bet12.py"
        if os.path.isfile(os.path.join(repo, w9)):
            selected.append(w9)

    logs: list[str] = [f"[tpu-py] interpreter={tpu_py} tests={len(selected)} mext={int(has_ext)}"]
    for rel in selected:
        rc, dt_one, out_one = run_captured([tpu_py, os.path.join(repo, rel)], cwd=repo, env=env)
        logs.append(f"--- {rel} (rc={rc}, {dt_one:.1f}s) ---\n{out_one.rstrip()}")
        if rc != 0:
            return rc, time.monotonic() - t0, "\n".join(logs) + "\n"
    return 0, time.monotonic() - t0, "\n".join(logs) + "\n"


def _run_tpu_host_test(
    repo: str,
    bdir: str,
    assets_dir: str,
    *,
    require_tpu_host: bool,
) -> tuple[int, float, str]:
    """Run C++23 `test_mahcu_tpu_host` binary when built/present."""
    t0 = time.monotonic()
    tpu_bin = _find_tpu_host_bin(repo, bdir)
    if tpu_bin is None:
        msg = (
            "test_mahcu_tpu_host binary not built "
            "(build hydra3_tpu/cpp into build/hydra3-tpu or set HYDRA3_TPU_HOST_BIN)"
        )
        if require_tpu_host:
            return 2, time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
        print(f"WARN: [check-all] skipping test_mahcu_tpu_host: {msg}", file=sys.stderr, flush=True)
        return 0, time.monotonic() - t0, f"WARN: skipped test_mahcu_tpu_host ({msg})\n"
    return run_captured([tpu_bin, os.path.abspath(assets_dir)], cwd=repo)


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


def _resolve_non_ctest_scope(
    repo: str,
    bdir: str,
    affected_ref: str | None,
) -> tuple[bool, tuple[str, ...], bool]:
    """Return `(run_scripts, tpu_py_tests, run_tpu_host)` respecting `--affected` when active."""
    if affected_ref is None:
        return True, TPU_CPU_CORE_TESTS, True
    ref = None if affected_ref == "auto" else affected_ref
    if os.path.isfile(os.path.join(bdir, "build.ninja")):
        plan = resolve_affected_ctests(repo, bdir, ref, auto_rebuild_rust=False)
        return plan.affected_script_tests, plan.affected_tpu_tests, plan.affected_tpu_host
    changed, _lbl, err = detect_changed_files(repo, ref)
    if err:
        return True, TPU_CPU_CORE_TESTS, True
    return resolve_affected_non_ctest(changed)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run static analysis, test-fast, script/TPU CPU suites, and GPU sanitizers."
    )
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
    ap.add_argument(
        "--tpu-only",
        action="store_true",
        help="Run only CPU TPU Python tests and test_mahcu_tpu_host (zero GPU, no CMake build)",
    )
    ap.add_argument(
        "--require-tpu",
        action="store_true",
        help="Fail instead of warning if Python 3.12 jax+safetensors TPU test env is missing",
    )
    ap.add_argument(
        "--require-tpu-host",
        action="store_true",
        help="Fail instead of warning if test_mahcu_tpu_host binary is not built",
    )
    raw_argv = [arg for arg in sys.argv[1:] if arg != "--"]
    a = ap.parse_args(raw_argv)
    ensure_mem_guarded_scope(sys.argv, label="check-all")

    here, bdir = os.path.dirname(os.path.abspath(__file__)), os.path.abspath(a.build_dir)
    repo = find_repo_root(here)
    cpus = max(1, os.cpu_count() or 8)
    affected_ref = a.affected
    if affected_ref is None:
        env_aff = os.environ.get("HYDRA3_AFFECTED", "").strip()
        if env_aff and env_aff.lower() not in ("0", "false", "no", "off"):
            affected_ref = env_aff
    require_tpu = a.require_tpu or os.environ.get("HYDRA3_REQUIRE_TPU_TESTS", "").lower() in (
        "1",
        "true",
        "yes",
    )
    require_tpu_host = a.require_tpu_host or os.environ.get(
        "HYDRA3_REQUIRE_TPU_HOST", ""
    ).lower() in ("1", "true", "yes")

    t0 = time.monotonic()
    run_scripts, tpu_py_tests, run_tpu_host = _resolve_non_ctest_scope(repo, bdir, affected_ref)

    if a.tpu_only:
        tpu_tests_to_run = tpu_py_tests if affected_ref is not None else TPU_CPU_CORE_TESTS
        failures: list[tuple[str, int, str]] = []
        if tpu_tests_to_run:
            rc_tpu, dt_tpu, out_tpu = _run_tpu_python_tests(
                repo, tpu_tests_to_run, require_tpu=require_tpu
            )
            report("tpu-python", rc_tpu, dt_tpu)
            if rc_tpu != 0:
                failures.append(("tpu-python", rc_tpu, out_tpu))
        if run_tpu_host or affected_ref is None:
            rc_host, dt_host, out_host = _run_tpu_host_test(
                repo, bdir, a.assets_dir, require_tpu_host=require_tpu_host
            )
            report("test_mahcu_tpu_host", rc_host, dt_host)
            if rc_host != 0:
                failures.append(("test_mahcu_tpu_host", rc_host, out_host))
        for name, _rc, out in failures:
            print(f"=== FAIL LOG: {name} ===\n{out.rstrip()}\n{'=' * 40}", file=sys.stderr)
        return 1 if failures else 0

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

    print("[check-all] Phase 1: static analysis || test-fast || script/TPU CPU suites", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        f_static = pool.submit(run_captured, static_cmd)
        f_fast = pool.submit(run_captured, fast_cmd)
        f_scripts = pool.submit(_run_script_tests, repo) if run_scripts else None
        f_tpu_py = (
            pool.submit(_run_tpu_python_tests, repo, tpu_py_tests, require_tpu=require_tpu)
            if tpu_py_tests
            else None
        )
        f_tpu_host = (
            pool.submit(
                _run_tpu_host_test, repo, bdir, a.assets_dir, require_tpu_host=require_tpu_host
            )
            if run_tpu_host
            else None
        )

        rc_fast, dt_fast, out_fast = f_fast.result()
        report("test-fast", rc_fast, dt_fast)
        print("[check-all] Phase 2: GPU compute-sanitizer gate", flush=True)
        t_san = time.monotonic()
        rc_san = subprocess.run(san_cmd, check=False).returncode
        dt_san = time.monotonic() - t_san
        report("gpu-sanitizers", rc_san, dt_san)

        rc_static, dt_static, out_static = f_static.result()
        report("static-analysis", rc_static, dt_static)
        rc_scripts, dt_scripts, out_scripts = (
            f_scripts.result() if f_scripts is not None else (0, 0.0, "")
        )
        if f_scripts is not None:
            report("test-scripts", rc_scripts, dt_scripts)
        rc_tpu_py, dt_tpu_py, out_tpu_py = (
            f_tpu_py.result() if f_tpu_py is not None else (0, 0.0, "")
        )
        if f_tpu_py is not None:
            report("tpu-python", rc_tpu_py, dt_tpu_py)
        rc_tpu_host, dt_tpu_host, out_tpu_host = (
            f_tpu_host.result() if f_tpu_host is not None else (0, 0.0, "")
        )
        if f_tpu_host is not None:
            report("test_mahcu_tpu_host", rc_tpu_host, dt_tpu_host)

    for name, rc, out in (
        ("static-analysis", rc_static, out_static),
        ("test-fast", rc_fast, out_fast),
        ("test-scripts", rc_scripts, out_scripts),
        ("tpu-python", rc_tpu_py, out_tpu_py),
        ("test_mahcu_tpu_host", rc_tpu_host, out_tpu_host),
    ):
        if rc != 0:
            print(f"=== FAIL LOG: {name} ===\n{out.rstrip()}\n{'=' * 40}", file=sys.stderr)

    dt = time.monotonic() - t0
    if rc_static or rc_fast or rc_san or rc_scripts or rc_tpu_py or rc_tpu_host:
        print(f"FAIL: check-all failed (total {dt:.1f}s)", file=sys.stderr)
        return 1
    print(
        f"OK: check-all passed (static {dt_static:.1f}s, test-fast {dt_fast:.1f}s, "
        f"scripts {dt_scripts:.1f}s, tpu-py {dt_tpu_py:.1f}s, tpu-host {dt_tpu_host:.1f}s, "
        f"sanitizers {dt_san:.1f}s, total {dt:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
