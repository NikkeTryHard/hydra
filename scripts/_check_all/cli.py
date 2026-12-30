"""Command-line orchestration for the parallel full-verification runner."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_pkg = sys.modules[__package__]


def _scripts_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
        help="Run only CPU TPU Python tests and TPU C++ host test binaries (zero GPU)",
    )
    ap.add_argument(
        "--require-tpu",
        action="store_true",
        help="Fail instead of warning if Python 3.12 jax+safetensors TPU test env is missing",
    )
    ap.add_argument(
        "--require-tpu-host",
        action="store_true",
        help="Fail instead of warning if any TPU C++ host test binary is missing or stale",
    )
    raw_argv = [arg for arg in sys.argv[1:] if arg != "--"]
    a = ap.parse_args(raw_argv)
    _pkg.ensure_mem_guarded_scope(sys.argv, label="check-all")

    here, bdir = _scripts_dir(), os.path.abspath(a.build_dir)
    repo = _pkg.find_repo_root(here)
    cpus = max(1, os.cpu_count() or 8)
    build_jobs = _pkg._bounded_build_jobs(cpus)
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
    raw_affected_ref = None if (affected_ref is None or affected_ref == "auto") else affected_ref
    force_full_affected = False
    eff_affected_ref: str | None = affected_ref
    if affected_ref is not None:
        eff_ref, force_full_affected, drift_reason = _pkg.compute_effective_affected_ref(
            repo, bdir, raw_affected_ref
        )
        if force_full_affected:
            print(
                f"[check-all] affected fail-safe -> full suite ({drift_reason})",
                flush=True,
            )
            eff_affected_ref = None
        elif eff_ref is not None:
            eff_affected_ref = eff_ref
        else:
            eff_affected_ref = "auto"

    run_scripts, tpu_py_tests, tpu_host_bins = _pkg._resolve_non_ctest_scope(
        repo, bdir, affected_ref
    )

    if a.tpu_only:
        tpu_tests_to_run = tpu_py_tests if affected_ref is not None else _pkg.TPU_CPU_CORE_TESTS
        tpu_hosts_to_run = tpu_host_bins if affected_ref is not None else _pkg.TPU_HOST_TEST_BINS
        built_tpu_bdir: str | None = None
        built_tpu_targets: frozenset[str] = frozenset()
        if a.build and (tpu_tests_to_run or tpu_hosts_to_run):
            t_tpu_b = time.monotonic()
            rc_tpu_b, built_tpu_bdir, built_tpu_targets = _pkg._prebuild_tpu(
                repo,
                build_jobs,
                host_bins=tpu_hosts_to_run,
                need_ext=bool(tpu_tests_to_run or tpu_hosts_to_run),
                require_tpu_host=require_tpu_host,
            )
            if built_tpu_bdir is not None or rc_tpu_b != 0:
                _pkg.report("tpu-build", rc_tpu_b, time.monotonic() - t_tpu_b)
            if rc_tpu_b != 0:
                return rc_tpu_b
        failures: list[tuple[str, int, str]] = []
        if tpu_tests_to_run:
            rc_tpu, dt_tpu, out_tpu = _pkg._run_tpu_python_tests(
                repo,
                tpu_tests_to_run,
                require_tpu=require_tpu,
                require_tpu_host=require_tpu_host,
                built_tpu_bdir=built_tpu_bdir,
                built_tpu_targets=built_tpu_targets,
            )
            _pkg.report("tpu-python", rc_tpu, dt_tpu)
            if rc_tpu != 0:
                failures.append(("tpu-python", rc_tpu, out_tpu))
        if tpu_hosts_to_run:
            rc_host, dt_host, out_host = _pkg._run_tpu_host_tests(
                repo,
                bdir,
                a.assets_dir,
                host_bins=tpu_hosts_to_run,
                require_tpu_host=require_tpu_host,
                built_tpu_bdir=built_tpu_bdir,
                built_tpu_targets=built_tpu_targets,
            )
            _pkg.report("tpu-host", rc_host, dt_host)
            if rc_host != 0:
                failures.append(("tpu-host", rc_host, out_host))
        for name, _rc, out in failures:
            print(f"=== FAIL LOG: {name} ===\n{out.rstrip()}\n{'=' * 40}", file=sys.stderr)
        return 1 if failures else 0

    mc_bdir, mc_is_explicit = _pkg._resolve_memcheck_build_dir(bdir)
    mc_env_raw = os.environ.get("HYDRA3_MEMCHECK_BUILD_DIR", "").strip()
    mc_env_rejected = (
        mc_bdir is None
        and bool(mc_env_raw)
        and mc_env_raw.lower() not in ("0", "off", "no", "false")
        and os.path.realpath(os.path.abspath(mc_env_raw)) != os.path.realpath(bdir)
    )
    built_tpu_bdir = None
    built_tpu_targets = frozenset()
    dirty_diff_mismatch = False
    if a.build:
        print("[check-all] Phase 0: build targets", flush=True)
        rc_build, prebuild_ran_full, dirty_diff_mismatch = _pkg._prebuild(
            bdir, None if force_full_affected else affected_ref, build_jobs
        )
        _pkg.report("build", rc_build, time.monotonic() - t0)
        if rc_build != 0:
            return rc_build
        if affected_ref is not None and prebuild_ran_full:
            force_full_affected = True
            eff_affected_ref = None
        if mc_bdir is not None:
            t_mc = time.monotonic()
            mc_kind = "explicit HYDRA3_MEMCHECK_BUILD_DIR" if mc_is_explicit else "auto-detected"
            print(
                f"[check-all] Phase 0b: build GPU memcheck binaries ({mc_kind}: {mc_bdir})",
                flush=True,
            )
            rc_mc = _pkg._prebuild_memcheck(
                bdir,
                mc_bdir,
                a.assets_dir,
                full=a.full,
                affected_ref=None if force_full_affected else affected_ref,
                build_jobs=build_jobs,
            )
            _pkg.report("memcheck-build", rc_mc, time.monotonic() - t_mc)
            if rc_mc != 0:
                return rc_mc
        if tpu_host_bins or tpu_py_tests:
            t_tpu_b = time.monotonic()
            rc_tpu_b, built_tpu_bdir, built_tpu_targets = _pkg._prebuild_tpu(
                repo,
                build_jobs,
                host_bins=tpu_host_bins,
                need_ext=bool(tpu_py_tests or tpu_host_bins),
                require_tpu_host=require_tpu_host,
            )
            if built_tpu_bdir is not None or rc_tpu_b != 0:
                _pkg.report("tpu-build", rc_tpu_b, time.monotonic() - t_tpu_b)
            if rc_tpu_b != 0:
                return rc_tpu_b

    aff_flags: list[str] = []
    if affected_ref is not None and not force_full_affected:
        if eff_affected_ref is None or eff_affected_ref == "auto":
            aff_flags = ["--affected"]
        else:
            aff_flags = ["--affected", eff_affected_ref]
    child_env = _pkg._build_child_env(
        os.environ,
        dirty_diff_mismatch=dirty_diff_mismatch,
        strip_memcheck_dir=mc_env_rejected,
    )
    static_cmd = [
        "cmake",
        "--build",
        bdir,
        "-j",
        str(build_jobs),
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
        f_tpu_py = (
            pool.submit(
                _pkg._run_tpu_python_tests,
                repo,
                tpu_py_tests,
                require_tpu=require_tpu,
                require_tpu_host=require_tpu_host,
                built_tpu_bdir=built_tpu_bdir,
                built_tpu_targets=built_tpu_targets,
            )
            if tpu_py_tests
            else None
        )
        f_tpu_host = (
            pool.submit(
                _pkg._run_tpu_host_tests,
                repo,
                bdir,
                a.assets_dir,
                host_bins=tpu_host_bins,
                require_tpu_host=require_tpu_host,
                built_tpu_bdir=built_tpu_bdir,
                built_tpu_targets=built_tpu_targets,
            )
            if tpu_host_bins
            else None
        )
        if a.build:
            _pkg._prewarm_ctest_discovery(bdir)
            f_static = pool.submit(_pkg.run_captured, static_cmd)
            f_fast = pool.submit(_pkg.run_captured, fast_cmd, env=child_env)
            f_scripts = pool.submit(_pkg._run_script_tests, repo) if run_scripts else None
            rc_fast, dt_fast, out_fast = f_fast.result()
            _pkg.report("test-fast", rc_fast, dt_fast)
            rc_static, dt_static, out_static = f_static.result()
            _pkg.report("static-analysis", rc_static, dt_static)
        else:
            # Without Phase-0 --build, static_cmd may trigger RERUN_CMAKE; finish it before
            # prewarming CTest discovery so PRE_TEST *_tests.cmake writes never race Phase 1.
            f_static = pool.submit(_pkg.run_captured, static_cmd)
            rc_static, dt_static, out_static = f_static.result()
            _pkg.report("static-analysis", rc_static, dt_static)
            _pkg._prewarm_ctest_discovery(bdir)
            f_fast = pool.submit(_pkg.run_captured, fast_cmd, env=child_env)
            f_scripts = pool.submit(_pkg._run_script_tests, repo) if run_scripts else None
            rc_fast, dt_fast, out_fast = f_fast.result()
            _pkg.report("test-fast", rc_fast, dt_fast)
        rc_scripts, dt_scripts, out_scripts = (
            f_scripts.result() if f_scripts is not None else (0, 0.0, "")
        )
        if f_scripts is not None:
            _pkg.report("test-scripts", rc_scripts, dt_scripts)
        rc_tpu_py, dt_tpu_py, out_tpu_py = (
            f_tpu_py.result() if f_tpu_py is not None else (0, 0.0, "")
        )
        if f_tpu_py is not None:
            _pkg.report("tpu-python", rc_tpu_py, dt_tpu_py)
        rc_tpu_host, dt_tpu_host, out_tpu_host = (
            f_tpu_host.result() if f_tpu_host is not None else (0, 0.0, "")
        )
        if f_tpu_host is not None:
            _pkg.report("tpu-host", rc_tpu_host, dt_tpu_host)

    print("[check-all] Phase 2: GPU compute-sanitizer gate", flush=True)
    t_san = time.monotonic()
    rc_san = _pkg.subprocess.run(san_cmd, env=child_env, check=False).returncode
    dt_san = time.monotonic() - t_san
    _pkg.report("gpu-sanitizers", rc_san, dt_san)

    for name, rc, out in (
        ("static-analysis", rc_static, out_static),
        ("test-fast", rc_fast, out_fast),
        ("test-scripts", rc_scripts, out_scripts),
        ("tpu-python", rc_tpu_py, out_tpu_py),
        ("tpu-host", rc_tpu_host, out_tpu_host),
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
