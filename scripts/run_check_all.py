#!/usr/bin/env python3
"""Parallel full-verification runner: build once, then (static || tests || scripts || TPU CPU), then GPU sanitizers."""

from __future__ import annotations

import argparse
import fcntl
import glob
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress

from _affected_tests import (
    TPU_CPU_CORE_TESTS,
    TPU_CPU_EXT_TESTS,
    TPU_HOST_TEST_BINS,
    _global_trigger_reason,
    compute_effective_affected_ref,
    detect_changed_files,
    find_repo_root,
    rebuild_rust_bc,
    resolve_affected_binaries,
    resolve_affected_ctests,
    resolve_affected_non_ctest,
    resolve_affected_tpu_host_bins,
    rust_bc_staleness,
)
from _mem_guard import ensure_mem_guarded_scope, read_effective_headroom_mib
from run_gpu_sanitizers import (
    _cmake_caches_compatible_for_memcheck,
)
from run_gpu_sanitizers import (
    build_jobs as _build_sanitizer_jobs,
)

TPU_EXT_TARGET = "_mahcu_tpu_ext"
_TPU_EXT_REQUIRED_TESTS = frozenset(
    (
        *TPU_CPU_EXT_TESTS,
        "hydra3_tpu/tests/test_wave8_pipeline.py",
        "hydra3_tpu/tests/test_wave85_trainer_eval.py",
        "hydra3_tpu/tests/test_wave9_vr1_bet12.py",
        "hydra3_tpu/tests/test_edit_scorer_vmem.py",
    )
)
_TPU_CPP_SRC_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl")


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
        encoding="utf-8",
        errors="replace",
    )
    return p.returncode, time.monotonic() - t0, p.stdout


def report(name: str, rc: int, dt: float) -> None:
    msg = f"PASS: {name} ({dt:.1f}s)" if rc == 0 else f"FAIL: {name} (exit {rc}, {dt:.1f}s)"
    print(f"[check-all] {msg}", file=sys.stderr if rc else sys.stdout, flush=True)


def _bounded_build_jobs(cpus: int) -> int:
    """Bound parallel compile jobs by CPU count and live RAM headroom (~2 GiB/job, cap 10)."""
    headroom_gib = max(1, read_effective_headroom_mib() // 1024)
    return max(1, min(cpus, 10, headroom_gib // 2))


def _read_cmake_cache(bdir: str) -> dict[str, str] | None:
    """Parse `KEY:TYPE=VALUE` entries from `<bdir>/CMakeCache.txt`, or None if unreadable."""
    cache_path = os.path.join(bdir, "CMakeCache.txt")
    if not os.path.isfile(cache_path):
        return None
    out: dict[str, str] = {}
    try:
        with open(cache_path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                ln = raw.strip()
                if not ln or ln.startswith(("#", "//")):
                    continue
                if "=" not in ln:
                    continue
                lhs, val = ln.split("=", 1)
                key = lhs.split(":", 1)[0].strip()
                if key:
                    out[key] = val.strip()
    except OSError:
        return None
    return out


def _cmake_bool_is_off(cache: dict[str, str] | None, key: str) -> bool:
    if cache is None or key not in cache:
        return False
    return cache[key].strip().upper() in ("OFF", "0", "FALSE", "NO")


def _memcheck_cache_matches(bdir: str, mc_bdir: str) -> bool:
    """Return True iff `mc_bdir` CMakeCache matches `bdir` arch/type/ASan and enables memcheck."""
    return _cmake_caches_compatible_for_memcheck(bdir, mc_bdir)


def _resolve_memcheck_build_dir(bdir: str) -> tuple[str | None, bool]:
    """Return `(mc_bdir, is_explicit)` for explicit env var or compatible sibling san-memcheck."""
    mc_env = os.environ.get("HYDRA3_MEMCHECK_BUILD_DIR", "").strip()
    if mc_env.lower() in ("0", "off", "no", "false"):
        return None, False
    if mc_env:
        mc_bdir = os.path.abspath(mc_env)
        if os.path.realpath(mc_bdir) == os.path.realpath(bdir):
            return None, False
        if not _memcheck_cache_matches(bdir, mc_bdir):
            print(
                f"WARN: [check-all] ignoring incompatible HYDRA3_MEMCHECK_BUILD_DIR={mc_bdir} "
                f"(CMakeCache mismatch with {bdir} or HYDRA3_DEVICE_SANITIZE_MEMCHECK=OFF)",
                file=sys.stderr,
                flush=True,
            )
            return None, False
        return mc_bdir, True
    cand = os.path.join(os.path.dirname(os.path.abspath(bdir)), "hydra3-san-memcheck")
    if (
        os.path.realpath(cand) != os.path.realpath(bdir)
        and os.path.isfile(os.path.join(cand, "build.ninja"))
        and _memcheck_cache_matches(bdir, cand)
    ):
        return cand, False
    return None, False


def _build_child_env(
    base_env: Mapping[str, str],
    *,
    dirty_diff_mismatch: bool,
    strip_memcheck_dir: bool,
) -> dict[str, str]:
    """Build authoritative child env for test-fast & gpu-sanitizers.

    Unconditionally strips `HYDRA3_AFFECTED` so explicit CLI `aff_flags` is the sole authority
    (preventing `HYDRA3_AFFECTED=1` from leaking into full-suite child runs), and strips an
    incompatible `HYDRA3_MEMCHECK_BUILD_DIR` when rejected by `_resolve_memcheck_build_dir`.
    """
    child_env = dict(base_env)
    child_env.pop("HYDRA3_AFFECTED", None)
    if strip_memcheck_dir:
        child_env.pop("HYDRA3_MEMCHECK_BUILD_DIR", None)
    if dirty_diff_mismatch:
        child_env["HYDRA3_AFFECTED_NO_COMMENT_SKIP"] = "1"
    return child_env


def _tpu_build_dir_candidates(repo: str) -> list[str]:
    cands: list[str] = []
    env_dir = os.environ.get("HYDRA3_TPU_BUILD_DIR", "").strip()
    if env_dir:
        cands.append(os.path.abspath(env_dir))
    cands.append(os.path.join(repo, "build", "hydra3-tpu"))
    cands.append(os.path.join(repo, "hydra3_tpu", "cpp", "build"))
    return cands


def _is_cmake_configured(d: str) -> bool:
    return os.path.isfile(os.path.join(d, "CMakeCache.txt")) and (
        os.path.isfile(os.path.join(d, "build.ninja"))
        or os.path.isfile(os.path.join(d, "Makefile"))
    )


def _find_configured_tpu_build_dir(repo: str) -> str | None:
    for cand in _tpu_build_dir_candidates(repo):
        if _is_cmake_configured(cand):
            return cand
    return None


def _tpu_cmake_has_target(tpu_bdir: str, target: str) -> bool:
    if os.path.isfile(os.path.join(tpu_bdir, "build.ninja")):
        try:
            p = subprocess.run(
                ["ninja", "-C", tpu_bdir, "-t", "query", target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except FileNotFoundError:
            return False
        return p.returncode == 0
    return os.path.isdir(os.path.join(tpu_bdir, "CMakeFiles", f"{target}.dir"))


def _newest_tpu_cpp_source_mtime_ns(repo: str) -> int:
    newest = 0
    roots = (
        os.path.join(repo, "hydra3_tpu", "cpp"),
        os.path.join(repo, "mahcu", "include"),
        os.path.join(repo, "mahcu", "src"),
    )
    for root_dir in roots:
        if not os.path.isdir(root_dir):
            continue
        for cur, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if not d.startswith("build") and d != "__pycache__"]
            for fn in files:
                if fn != "CMakeLists.txt" and not fn.endswith(_TPU_CPP_SRC_EXTS):
                    continue
                try:
                    mtime_ns = os.stat(os.path.join(cur, fn)).st_mtime_ns
                except OSError:
                    continue
                newest = max(newest, mtime_ns)
    return newest


def _find_mahcu_tpu_ext_dir(repo: str, preferred_dir: str | None = None) -> str | None:
    if preferred_dir and glob.glob(os.path.join(preferred_dir, f"{TPU_EXT_TARGET}*.so")):
        return preferred_dir
    configured = _find_configured_tpu_build_dir(repo)
    cands = [configured] if configured is not None else _tpu_build_dir_candidates(repo)
    for cand in cands:
        if cand and glob.glob(os.path.join(cand, f"{TPU_EXT_TARGET}*.so")):
            return cand
    return None


def _tpu_cpu_env(repo: str, ext_dir: str | None = None) -> dict[str, str]:
    env = {**os.environ}
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(repo, ".pixi", "jax-cache-tpu-v1"))
    env.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
    env.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
    parts: list[str] = []
    resolved_ext_dir = ext_dir if ext_dir is not None else _find_mahcu_tpu_ext_dir(repo)
    if resolved_ext_dir:
        parts.append(resolved_ext_dir)
    tpu_root = os.path.join(repo, "hydra3_tpu")
    if tpu_root not in parts:
        parts.append(tpu_root)
    old_pp = env.get("PYTHONPATH", "").strip()
    if old_pp:
        parts.append(old_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _find_tpu_python(repo: str, ext_dir: str | None = None) -> str | None:
    """Locate a Python 3.12+ interpreter with `jax` + `safetensors` (preferring one matching `_mahcu_tpu_ext`)."""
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

    probe_env = _tpu_cpu_env(repo, ext_dir=ext_dir)
    seen: set[str] = set()
    first_jax_py: str | None = None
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
            if first_jax_py is None:
                first_jax_py = cand
            if _has_mahcu_tpu_ext(cand, probe_env):
                return cand
    return first_jax_py


def _has_mahcu_tpu_ext(tpu_py: str, env: dict[str, str]) -> bool:
    probe = subprocess.run(
        [tpu_py, "-c", "import _mahcu_tpu_ext"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return probe.returncode == 0


def _find_tpu_host_bin(
    repo: str,
    bdir: str,
    bin_name: str = "test_mahcu_tpu_host",
    preferred_dir: str | None = None,
) -> tuple[str | None, bool]:
    env_bin = os.environ.get("HYDRA3_TPU_HOST_BIN", "").strip()
    if (
        bin_name == "test_mahcu_tpu_host"
        and env_bin
        and os.path.isfile(env_bin)
        and os.access(env_bin, os.X_OK)
    ):
        return env_bin, True
    candidates: list[str] = []
    if preferred_dir:
        candidates.append(os.path.join(preferred_dir, bin_name))
    if env_bin:
        candidates.append(os.path.join(os.path.dirname(env_bin), bin_name))
    configured = _find_configured_tpu_build_dir(repo)
    if configured:
        candidates.append(os.path.join(configured, bin_name))
    for cand_dir in _tpu_build_dir_candidates(repo):
        candidates.append(os.path.join(cand_dir, bin_name))
    candidates.extend(
        [
            os.path.join(bdir, bin_name),
            os.path.join(bdir, "hydra3_tpu", bin_name),
        ]
    )
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand, False
    return None, False


def _prebuild_tpu(
    repo: str,
    build_jobs: int,
    *,
    host_bins: Sequence[str],
    need_ext: bool,
    require_tpu_host: bool = False,
) -> tuple[int, str | None, frozenset[str]]:
    """Build configured `build/hydra3-tpu` targets; log loudly and skip only if configure is absent."""
    tpu_bdir = _find_configured_tpu_build_dir(repo)
    if tpu_bdir is None:
        print(
            "WARN: [check-all] build/hydra3-tpu is not CMake-configured; skipping TPU C++ prebuild "
            "(configure with `cmake -S hydra3_tpu/cpp -B build/hydra3-tpu -G Ninja`)",
            file=sys.stderr,
            flush=True,
        )
        return 0, None, frozenset()

    tpu_cache = _read_cmake_cache(tpu_bdir)
    targets: list[str] = []
    if need_ext:
        if _tpu_cmake_has_target(tpu_bdir, TPU_EXT_TARGET):
            targets.append(TPU_EXT_TARGET)
        elif _cmake_bool_is_off(tpu_cache, "HYDRA3_TPU_BUILD_PYTHON"):
            msg = (
                f"{tpu_bdir} has HYDRA3_TPU_BUILD_PYTHON=OFF, disabling {TPU_EXT_TARGET} "
                "(reconfigure with -DHYDRA3_TPU_BUILD_PYTHON=ON)"
            )
            if require_tpu_host:
                print(f"ERROR: [check-all] {msg}", file=sys.stderr, flush=True)
                return 2, tpu_bdir, frozenset()
            print(f"WARN: [check-all] {msg}", file=sys.stderr, flush=True)
        else:
            print(
                f"WARN: [check-all] {TPU_EXT_TARGET} target is not enabled in {tpu_bdir} "
                "(reconfigure with -DHYDRA3_TPU_BUILD_PYTHON=ON and nanobind to build it)",
                file=sys.stderr,
                flush=True,
            )
    for bname in host_bins:
        if _tpu_cmake_has_target(tpu_bdir, bname):
            targets.append(bname)
        else:
            print(
                f"WARN: [check-all] TPU host target {bname} is not configured in {tpu_bdir} "
                "(reconfigure build/hydra3-tpu from hydra3_tpu/cpp/CMakeLists.txt)",
                file=sys.stderr,
                flush=True,
            )
    if not targets:
        return 0, tpu_bdir, frozenset()

    print(
        f"[check-all] Phase 0c: build TPU C++ targets ({tpu_bdir}): {' '.join(targets)}",
        flush=True,
    )
    cmd = ["cmake", "--build", tpu_bdir, "--target", *targets, "-j", str(build_jobs)]
    rc = subprocess.run(cmd, check=False).returncode
    if (
        rc == 0
        and TPU_EXT_TARGET in targets
        and not glob.glob(os.path.join(tpu_bdir, f"{TPU_EXT_TARGET}*.so"))
    ):
        print(
            f"ERROR: [check-all] built {TPU_EXT_TARGET} in {tpu_bdir} but no .so artifact was produced",
            file=sys.stderr,
            flush=True,
        )
        return 2, tpu_bdir, frozenset()
    return rc, tpu_bdir, frozenset(targets) if rc == 0 else frozenset()


def _run_script_tests(repo: str) -> tuple[int, float, str]:
    """Run CPU-only Python script unit tests (`python -m pytest -q scripts/cluster`)."""
    cmd = [sys.executable, "-m", "pytest", "-q", "scripts/cluster"]
    return run_captured(cmd, cwd=repo)


def _run_tpu_python_tests(
    repo: str,
    tests: Sequence[str],
    *,
    require_tpu: bool,
    require_tpu_host: bool = False,
    built_tpu_bdir: str | None = None,
    built_tpu_targets: frozenset[str] = frozenset(),
) -> tuple[int, float, str]:
    """Run CPU-only TPU Python test scripts under `JAX_PLATFORMS=cpu` & `CUDA_VISIBLE_DEVICES=''`."""
    t0 = time.monotonic()
    tpu_bdir = built_tpu_bdir or _find_configured_tpu_build_dir(repo)
    ext_dir = _find_mahcu_tpu_ext_dir(repo, preferred_dir=built_tpu_bdir)
    ext_target_configured = bool(
        tpu_bdir is not None and _tpu_cmake_has_target(tpu_bdir, TPU_EXT_TARGET)
    )
    if tpu_bdir is not None:
        if require_tpu_host:
            tpu_cache = _read_cmake_cache(tpu_bdir)
            if _cmake_bool_is_off(tpu_cache, "HYDRA3_TPU_BUILD_PYTHON"):
                msg = (
                    f"{tpu_bdir} has HYDRA3_TPU_BUILD_PYTHON=OFF; reconfigure with "
                    "-DHYDRA3_TPU_BUILD_PYTHON=ON so _mahcu_tpu_ext stays enabled"
                )
                return 2, time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
        if ext_target_configured and ext_dir is None:
            msg = (
                f"{TPU_EXT_TARGET} is configured in {tpu_bdir} but missing on disk; "
                "rebuild build/hydra3-tpu or pass --build"
            )
            return 2, time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
    if ext_dir and TPU_EXT_TARGET not in built_tpu_targets:
        newest_src = _newest_tpu_cpp_source_mtime_ns(repo)
        ext_sos = glob.glob(os.path.join(ext_dir, f"{TPU_EXT_TARGET}*.so"))
        if ext_sos and newest_src > 0:
            try:
                newest_so = max(os.stat(p).st_mtime_ns for p in ext_sos)
            except OSError:
                newest_so = newest_src
            if newest_so < newest_src:
                msg = (
                    f"{TPU_EXT_TARGET} in {ext_dir} is older than hydra3_tpu/cpp or mahcu "
                    "sources; rebuild build/hydra3-tpu or pass --build"
                )
                if require_tpu_host or ext_target_configured:
                    return 2, time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
                print(f"WARN: [check-all] {msg}", file=sys.stderr, flush=True)

    tpu_py = _find_tpu_python(repo, ext_dir=ext_dir)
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

    env = _tpu_cpu_env(repo, ext_dir=ext_dir)
    has_ext = _has_mahcu_tpu_ext(tpu_py, env)
    selected = [rel for rel in tests if os.path.isfile(os.path.join(repo, rel))]
    w9 = "hydra3_tpu/tests/test_wave9_vr1_bet12.py"
    wants_w9 = (
        any(rel in TPU_CPU_CORE_TESTS for rel in selected)
        and w9 not in selected
        and os.path.isfile(os.path.join(repo, w9))
    )
    if wants_w9:
        selected.append(w9)

    skip_notes: list[str] = []
    if not has_ext:
        ext_req = [rel for rel in selected if rel in _TPU_EXT_REQUIRED_TESTS]
        if ext_req:
            if ext_target_configured:
                msg = (
                    f"{TPU_EXT_TARGET} is configured in {tpu_bdir} but not importable by "
                    f"{tpu_py} (ext_dir={ext_dir or 'none'}); cannot run {', '.join(ext_req)}"
                )
                return 2, time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
            for rel in ext_req:
                warn = (
                    f"WARN: [check-all] {TPU_EXT_TARGET} not importable by {tpu_py} "
                    f"(ext_dir={ext_dir or 'none'}); skipping {rel} "
                    "(configure/build build/hydra3-tpu with nanobind to run native ext tests)"
                )
                print(warn, file=sys.stderr, flush=True)
                skip_notes.append(warn)
            selected = [rel for rel in selected if rel not in _TPU_EXT_REQUIRED_TESTS]

    logs: list[str] = [
        (
            f"[tpu-py] interpreter={tpu_py} tests={len(selected)} mext={int(has_ext)} "
            f"ext_dir={ext_dir or 'none'}"
        ),
        *skip_notes,
    ]
    for rel in selected:
        rc, dt_one, out_one = run_captured([tpu_py, os.path.join(repo, rel)], cwd=repo, env=env)
        logs.append(f"--- {rel} (rc={rc}, {dt_one:.1f}s) ---\n{out_one.rstrip()}")
        if rc != 0:
            return rc, time.monotonic() - t0, "\n".join(logs) + "\n"
    return 0, time.monotonic() - t0, "\n".join(logs) + "\n"


def _run_tpu_host_tests(
    repo: str,
    bdir: str,
    assets_dir: str,
    *,
    host_bins: Sequence[str] = TPU_HOST_TEST_BINS,
    require_tpu_host: bool,
    built_tpu_bdir: str | None = None,
    built_tpu_targets: frozenset[str] = frozenset(),
) -> tuple[int, float, str]:
    """Run all requested C++23 TPU host test binaries (`test_mahcu_tpu_host`, `test_ext_*_host`)."""
    t0 = time.monotonic()
    newest_src = (
        0
        if all(bname in built_tpu_targets for bname in host_bins)
        else _newest_tpu_cpp_source_mtime_ns(repo)
    )
    abs_assets = os.path.abspath(assets_dir)
    logs: list[str] = []
    missing: list[str] = []
    stale: list[str] = []

    for bname in host_bins:
        tpu_bin, is_explicit_env = _find_tpu_host_bin(
            repo, bdir, bname, preferred_dir=built_tpu_bdir
        )
        if tpu_bin is None:
            missing.append(bname)
            continue
        if bname not in built_tpu_targets and not is_explicit_env and newest_src > 0:
            try:
                bin_mtime = os.stat(tpu_bin).st_mtime_ns
            except OSError:
                bin_mtime = 0
            if bin_mtime < newest_src:
                stale.append(f"{bname} ({tpu_bin})")
                continue
        rc_one, dt_one, out_one = run_captured([tpu_bin, abs_assets], cwd=repo)
        logs.append(f"--- {bname} ({tpu_bin}, rc={rc_one}, {dt_one:.1f}s) ---\n{out_one.rstrip()}")
        if rc_one != 0:
            return rc_one, time.monotonic() - t0, "\n".join(logs) + "\n"

    if missing or stale:
        issues: list[str] = []
        if missing:
            issues.append(f"missing: {', '.join(missing)}")
        if stale:
            issues.append(f"stale (refused to run): {', '.join(stale)}")
        msg = (
            f"TPU C++ host test binaries incomplete ({'; '.join(issues)}); "
            "configure/build hydra3_tpu/cpp into build/hydra3-tpu "
            "(`cmake -S hydra3_tpu/cpp -B build/hydra3-tpu -G Ninja && "
            "cmake --build build/hydra3-tpu -j`) or set HYDRA3_TPU_HOST_BIN"
        )
        if require_tpu_host:
            logs.append(f"ERROR: [check-all] {msg}")
            return 2, time.monotonic() - t0, "\n".join(logs) + "\n"
        print(f"WARN: [check-all] {msg}", file=sys.stderr, flush=True)
        logs.append(f"WARN: {msg}")
    return 0, time.monotonic() - t0, "\n".join(logs) + "\n"


def _prebuild(bdir: str, affected_ref: str | None, build_jobs: int) -> tuple[int, bool, bool]:
    """Build required binaries upfront; return `(rc, ran_full, dirty_diff_mismatch)`."""
    if not os.path.isfile(os.path.join(bdir, "build.ninja")):
        print(
            f"ERROR: {bdir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2, False, False
    repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    if affected_ref is None:
        changed, _lbl, err = detect_changed_files(repo)
        if not err:
            rust_stale, _reason = rust_bc_staleness(repo, changed)
            if rust_stale:
                rc_rust = rebuild_rust_bc(repo)
                if rc_rust != 0:
                    return rc_rust, True, False
        rc = subprocess.run(
            ["cmake", "--build", bdir, "-j", str(build_jobs)], check=False
        ).returncode
        return rc, True, False

    raw_ref = None if affected_ref == "auto" else affected_ref
    eff_ref, force_full, drift_reason = compute_effective_affected_ref(repo, bdir, raw_ref)
    plan = resolve_affected_ctests(
        repo,
        bdir,
        raw_ref,
        auto_rebuild_rust=True,
    )
    run_all = force_full or plan.run_all
    plan_reason = drift_reason if (force_full and not plan.run_all) else plan.reason
    print(
        f"[check-all] affected ({plan.diff_label}, {len(plan.changed_files)} changed): "
        f"{plan_reason}",
        flush=True,
    )
    if run_all:
        rc = subprocess.run(
            ["cmake", "--build", bdir, "-j", str(build_jobs)], check=False
        ).returncode
        return rc, True, plan.dirty_diff_mismatch
    targets = sorted(plan.affected_bins)
    if not targets:
        return 0, False, plan.dirty_diff_mismatch
    rc = subprocess.run(
        ["ninja", "-C", bdir, "-j", str(build_jobs), *targets], check=False
    ).returncode
    if rc != 0:
        return rc, False, plan.dirty_diff_mismatch
    plan2 = resolve_affected_ctests(
        repo,
        bdir,
        eff_ref,
        auto_rebuild_rust=False,
        allow_comment_only_skip=not plan.dirty_diff_mismatch,
    )
    if plan2.run_all:
        rc = subprocess.run(
            ["cmake", "--build", bdir, "-j", str(build_jobs)], check=False
        ).returncode
        return rc, True, plan.dirty_diff_mismatch or plan2.dirty_diff_mismatch
    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
    if extra_bins:
        rc = subprocess.run(
            ["ninja", "-C", bdir, "-j", str(build_jobs), *extra_bins], check=False
        ).returncode
        return rc, False, plan.dirty_diff_mismatch or plan2.dirty_diff_mismatch
    return 0, False, plan.dirty_diff_mismatch or plan2.dirty_diff_mismatch


def _memcheck_gpu_bins(bdir: str, assets_dir: str, full: bool) -> list[str]:
    """Return sorted build-dir-relative GPU memcheck targets (excluding CPU-only targets)."""
    jobs = _build_sanitizer_jobs(bdir, assets_dir, full)
    return sorted({os.path.relpath(j.exe, bdir) for j in jobs if j.tool == "memcheck"})


def _prebuild_memcheck(
    bdir: str,
    mc_bdir: str,
    assets_dir: str,
    *,
    full: bool,
    affected_ref: str | None,
    build_jobs: int,
) -> int:
    """Build only affected GPU memcheck binaries in `mc_bdir` (never CPU-only targets)."""
    if not os.path.isfile(os.path.join(mc_bdir, "build.ninja")):
        print(
            f"ERROR: {mc_bdir}/build.ninja not found (configure san-memcheck preset first)",
            file=sys.stderr,
        )
        return 2
    mc_bins = _memcheck_gpu_bins(bdir, assets_dir, full)
    if not mc_bins:
        return 0
    if affected_ref is None:
        return subprocess.run(
            ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *mc_bins], check=False
        ).returncode

    repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    raw_ref = None if affected_ref == "auto" else affected_ref
    mc_eff_ref, mc_force_full, _mc_reason = compute_effective_affected_ref(repo, mc_bdir, raw_ref)
    if mc_force_full:
        return subprocess.run(
            ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *mc_bins], check=False
        ).returncode
    plan = resolve_affected_binaries(repo, mc_bdir, mc_bins, raw_ref, auto_rebuild_rust=False)
    targets = mc_bins if plan.run_all else sorted(plan.affected_bins)
    if not targets:
        print(
            "[check-all] Phase 0b: 0 GPU memcheck binaries affected — skipping memcheck build",
            flush=True,
        )
        return 0
    rc = subprocess.run(
        ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *targets], check=False
    ).returncode
    if rc != 0:
        return rc
    if not plan.run_all:
        plan2 = resolve_affected_binaries(
            repo,
            mc_bdir,
            mc_bins,
            mc_eff_ref,
            auto_rebuild_rust=False,
            allow_comment_only_skip=not plan.dirty_diff_mismatch,
        )
        extra = mc_bins if plan2.run_all else sorted(plan2.affected_bins - plan.affected_bins)
        if extra:
            return subprocess.run(
                ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *extra], check=False
            ).returncode
    return 0


def _prewarm_ctest_discovery(bdir: str) -> None:
    """Run `ctest -N` once serially so PRE_TEST `*_tests.cmake` writes never race Phase 1."""
    if not os.path.isfile(os.path.join(bdir, "CTestTestfile.cmake")):
        return
    ctest_bin = shutil.which("ctest")
    if not ctest_bin:
        return
    lock_path = os.path.join(bdir, ".ctest_discovery.lock")
    with ExitStack() as stack:
        try:
            lock_f = stack.enter_context(open(lock_path, "a+", encoding="utf-8"))
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except OSError:
            stack.close()
        with suppress(OSError):
            subprocess.run(
                [ctest_bin, "--test-dir", bdir, "-N"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def _resolve_non_ctest_scope(
    repo: str,
    bdir: str,
    affected_ref: str | None,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Return `(run_scripts, tpu_py_tests, tpu_host_bins)` respecting `--affected` when active."""
    if affected_ref is None:
        return True, TPU_CPU_CORE_TESTS, TPU_HOST_TEST_BINS
    ref = None if affected_ref == "auto" else affected_ref
    eff_ref, force_full, _drift_reason = compute_effective_affected_ref(repo, bdir, ref)
    if force_full:
        return True, tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS))), TPU_HOST_TEST_BINS
    changed, _lbl, err = detect_changed_files(repo, eff_ref)
    if err:
        return True, tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS))), TPU_HOST_TEST_BINS
    if any(_global_trigger_reason(rel) is not None for rel in changed):
        run_scripts, tpu_py_tests, _ = resolve_affected_non_ctest(changed, run_all=True)
        return run_scripts, tpu_py_tests, resolve_affected_tpu_host_bins(changed, run_all=True)
    run_scripts_dir, direct_tpu_tests, _ = resolve_affected_non_ctest(changed)
    if os.path.isfile(os.path.join(bdir, "build.ninja")):
        plan = resolve_affected_ctests(repo, bdir, ref, auto_rebuild_rust=False)
        tpu_tests = (
            tuple(sorted(set(plan.affected_tpu_tests) | set(direct_tpu_tests)))
            if plan.run_all
            else plan.affected_tpu_tests
        )
        return plan.affected_script_tests, tpu_tests, plan.affected_tpu_host_bins
    return run_scripts_dir, direct_tpu_tests, resolve_affected_tpu_host_bins(changed)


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
    ensure_mem_guarded_scope(sys.argv, label="check-all")

    here, bdir = os.path.dirname(os.path.abspath(__file__)), os.path.abspath(a.build_dir)
    repo = find_repo_root(here)
    cpus = max(1, os.cpu_count() or 8)
    build_jobs = _bounded_build_jobs(cpus)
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
        eff_ref, force_full_affected, drift_reason = compute_effective_affected_ref(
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

    run_scripts, tpu_py_tests, tpu_host_bins = _resolve_non_ctest_scope(repo, bdir, affected_ref)

    if a.tpu_only:
        tpu_tests_to_run = tpu_py_tests if affected_ref is not None else TPU_CPU_CORE_TESTS
        tpu_hosts_to_run = tpu_host_bins if affected_ref is not None else TPU_HOST_TEST_BINS
        built_tpu_bdir: str | None = None
        built_tpu_targets: frozenset[str] = frozenset()
        if a.build and (tpu_tests_to_run or tpu_hosts_to_run):
            t_tpu_b = time.monotonic()
            rc_tpu_b, built_tpu_bdir, built_tpu_targets = _prebuild_tpu(
                repo,
                build_jobs,
                host_bins=tpu_hosts_to_run,
                need_ext=bool(tpu_tests_to_run or tpu_hosts_to_run),
                require_tpu_host=require_tpu_host,
            )
            if built_tpu_bdir is not None or rc_tpu_b != 0:
                report("tpu-build", rc_tpu_b, time.monotonic() - t_tpu_b)
            if rc_tpu_b != 0:
                return rc_tpu_b
        failures: list[tuple[str, int, str]] = []
        if tpu_tests_to_run:
            rc_tpu, dt_tpu, out_tpu = _run_tpu_python_tests(
                repo,
                tpu_tests_to_run,
                require_tpu=require_tpu,
                require_tpu_host=require_tpu_host,
                built_tpu_bdir=built_tpu_bdir,
                built_tpu_targets=built_tpu_targets,
            )
            report("tpu-python", rc_tpu, dt_tpu)
            if rc_tpu != 0:
                failures.append(("tpu-python", rc_tpu, out_tpu))
        if tpu_hosts_to_run:
            rc_host, dt_host, out_host = _run_tpu_host_tests(
                repo,
                bdir,
                a.assets_dir,
                host_bins=tpu_hosts_to_run,
                require_tpu_host=require_tpu_host,
                built_tpu_bdir=built_tpu_bdir,
                built_tpu_targets=built_tpu_targets,
            )
            report("tpu-host", rc_host, dt_host)
            if rc_host != 0:
                failures.append(("tpu-host", rc_host, out_host))
        for name, _rc, out in failures:
            print(f"=== FAIL LOG: {name} ===\n{out.rstrip()}\n{'=' * 40}", file=sys.stderr)
        return 1 if failures else 0

    mc_bdir, mc_is_explicit = _resolve_memcheck_build_dir(bdir)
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
        rc_build, prebuild_ran_full, dirty_diff_mismatch = _prebuild(
            bdir, None if force_full_affected else affected_ref, build_jobs
        )
        report("build", rc_build, time.monotonic() - t0)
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
            rc_mc = _prebuild_memcheck(
                bdir,
                mc_bdir,
                a.assets_dir,
                full=a.full,
                affected_ref=None if force_full_affected else affected_ref,
                build_jobs=build_jobs,
            )
            report("memcheck-build", rc_mc, time.monotonic() - t_mc)
            if rc_mc != 0:
                return rc_mc
        if tpu_host_bins or tpu_py_tests:
            t_tpu_b = time.monotonic()
            rc_tpu_b, built_tpu_bdir, built_tpu_targets = _prebuild_tpu(
                repo,
                build_jobs,
                host_bins=tpu_host_bins,
                need_ext=bool(tpu_py_tests or tpu_host_bins),
                require_tpu_host=require_tpu_host,
            )
            if built_tpu_bdir is not None or rc_tpu_b != 0:
                report("tpu-build", rc_tpu_b, time.monotonic() - t_tpu_b)
            if rc_tpu_b != 0:
                return rc_tpu_b

    aff_flags: list[str] = []
    if affected_ref is not None and not force_full_affected:
        if eff_affected_ref is None or eff_affected_ref == "auto":
            aff_flags = ["--affected"]
        else:
            aff_flags = ["--affected", eff_affected_ref]
    child_env = _build_child_env(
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
                _run_tpu_python_tests,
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
                _run_tpu_host_tests,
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
            _prewarm_ctest_discovery(bdir)
            f_static = pool.submit(run_captured, static_cmd)
            f_fast = pool.submit(run_captured, fast_cmd, env=child_env)
            f_scripts = pool.submit(_run_script_tests, repo) if run_scripts else None
            rc_fast, dt_fast, out_fast = f_fast.result()
            report("test-fast", rc_fast, dt_fast)
            rc_static, dt_static, out_static = f_static.result()
            report("static-analysis", rc_static, dt_static)
        else:
            # Without Phase-0 --build, static_cmd may trigger RERUN_CMAKE; finish it before
            # prewarming CTest discovery so PRE_TEST *_tests.cmake writes never race Phase 1.
            f_static = pool.submit(run_captured, static_cmd)
            rc_static, dt_static, out_static = f_static.result()
            report("static-analysis", rc_static, dt_static)
            _prewarm_ctest_discovery(bdir)
            f_fast = pool.submit(run_captured, fast_cmd, env=child_env)
            f_scripts = pool.submit(_run_script_tests, repo) if run_scripts else None
            rc_fast, dt_fast, out_fast = f_fast.result()
            report("test-fast", rc_fast, dt_fast)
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
            report("tpu-host", rc_tpu_host, dt_tpu_host)

    print("[check-all] Phase 2: GPU compute-sanitizer gate", flush=True)
    t_san = time.monotonic()
    rc_san = subprocess.run(san_cmd, env=child_env, check=False).returncode
    dt_san = time.monotonic() - t_san
    report("gpu-sanitizers", rc_san, dt_san)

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


if __name__ == "__main__":
    raise SystemExit(main())
