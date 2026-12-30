"""TPU Python interpreter discovery and CPU-only TPU Python test execution."""

from __future__ import annotations

import glob
import os
import shutil
import sys
from collections.abc import Sequence

_pkg = sys.modules[__package__]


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
    resolved_ext_dir = ext_dir if ext_dir is not None else _pkg._find_mahcu_tpu_ext_dir(repo)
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

    probe_env = _pkg._tpu_cpu_env(repo, ext_dir=ext_dir)
    seen: set[str] = set()
    first_jax_py: str | None = None
    for cand in candidates:
        if not cand or not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            continue
        real = os.path.realpath(cand)
        if real in seen:
            continue
        seen.add(real)
        probe = _pkg.subprocess.run(
            [cand, "-c", "import jax, safetensors"],
            env=probe_env,
            stdout=_pkg.subprocess.DEVNULL,
            stderr=_pkg.subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            if first_jax_py is None:
                first_jax_py = cand
            if _pkg._has_mahcu_tpu_ext(cand, probe_env):
                return cand
    return first_jax_py


def _has_mahcu_tpu_ext(tpu_py: str, env: dict[str, str]) -> bool:
    probe = _pkg.subprocess.run(
        [tpu_py, "-c", "import _mahcu_tpu_ext"],
        env=env,
        stdout=_pkg.subprocess.DEVNULL,
        stderr=_pkg.subprocess.DEVNULL,
        check=False,
    )
    return probe.returncode == 0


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
    t0 = _pkg.time.monotonic()
    tpu_bdir = built_tpu_bdir or _pkg._find_configured_tpu_build_dir(repo)
    ext_dir = _pkg._find_mahcu_tpu_ext_dir(repo, preferred_dir=built_tpu_bdir)
    ext_target_configured = bool(
        tpu_bdir is not None and _pkg._tpu_cmake_has_target(tpu_bdir, _pkg.TPU_EXT_TARGET)
    )
    if tpu_bdir is not None:
        if require_tpu_host:
            tpu_cache = _pkg._read_cmake_cache(tpu_bdir)
            if _pkg._cmake_bool_is_off(tpu_cache, "HYDRA3_TPU_BUILD_PYTHON"):
                msg = (
                    f"{tpu_bdir} has HYDRA3_TPU_BUILD_PYTHON=OFF; reconfigure with "
                    "-DHYDRA3_TPU_BUILD_PYTHON=ON so _mahcu_tpu_ext stays enabled"
                )
                return 2, _pkg.time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
        if ext_target_configured and ext_dir is None:
            msg = (
                f"{_pkg.TPU_EXT_TARGET} is configured in {tpu_bdir} but missing on disk; "
                "rebuild build/hydra3-tpu or pass --build"
            )
            return 2, _pkg.time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
    if ext_dir and _pkg.TPU_EXT_TARGET not in built_tpu_targets:
        newest_src = _pkg._newest_tpu_cpp_source_mtime_ns(repo)
        ext_sos = glob.glob(os.path.join(ext_dir, f"{_pkg.TPU_EXT_TARGET}*.so"))
        if ext_sos and newest_src > 0:
            try:
                newest_so = max(os.stat(p).st_mtime_ns for p in ext_sos)
            except OSError:
                newest_so = newest_src
            if newest_so < newest_src:
                msg = (
                    f"{_pkg.TPU_EXT_TARGET} in {ext_dir} is older than hydra3_tpu/cpp or mahcu "
                    "sources; rebuild build/hydra3-tpu or pass --build"
                )
                if require_tpu_host or ext_target_configured:
                    return 2, _pkg.time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
                print(f"WARN: [check-all] {msg}", file=sys.stderr, flush=True)

    tpu_py = _pkg._find_tpu_python(repo, ext_dir=ext_dir)
    if tpu_py is None:
        msg = (
            "no Python 3.12 environment with `jax` + `safetensors` found "
            "(checked HYDRA3_TPU_PYTHON, ~/.pyenv/versions/3.12.*, python3.12, current python)"
        )
        if require_tpu:
            return 2, _pkg.time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
        print(
            f"WARN: [check-all] skipping CPU TPU Python suite: {msg}", file=sys.stderr, flush=True
        )
        return 0, _pkg.time.monotonic() - t0, f"WARN: skipped CPU TPU Python suite ({msg})\n"

    env = _pkg._tpu_cpu_env(repo, ext_dir=ext_dir)
    has_ext = _pkg._has_mahcu_tpu_ext(tpu_py, env)
    selected = [rel for rel in tests if os.path.isfile(os.path.join(repo, rel))]
    w9 = "hydra3_tpu/tests/test_wave9_vr1_bet12.py"
    wants_w9 = (
        any(rel in _pkg.TPU_CPU_CORE_TESTS for rel in selected)
        and w9 not in selected
        and os.path.isfile(os.path.join(repo, w9))
    )
    if wants_w9:
        selected.append(w9)

    skip_notes: list[str] = []
    if not has_ext:
        ext_req = [rel for rel in selected if rel in _pkg._TPU_EXT_REQUIRED_TESTS]
        if ext_req:
            if ext_target_configured:
                msg = (
                    f"{_pkg.TPU_EXT_TARGET} is configured in {tpu_bdir} but not importable by "
                    f"{tpu_py} (ext_dir={ext_dir or 'none'}); cannot run {', '.join(ext_req)}"
                )
                return 2, _pkg.time.monotonic() - t0, f"ERROR: [check-all] {msg}\n"
            for rel in ext_req:
                warn = (
                    f"WARN: [check-all] {_pkg.TPU_EXT_TARGET} not importable by {tpu_py} "
                    f"(ext_dir={ext_dir or 'none'}); skipping {rel} "
                    "(configure/build build/hydra3-tpu with nanobind to run native ext tests)"
                )
                print(warn, file=sys.stderr, flush=True)
                skip_notes.append(warn)
            selected = [rel for rel in selected if rel not in _pkg._TPU_EXT_REQUIRED_TESTS]

    logs: list[str] = [
        (
            f"[tpu-py] interpreter={tpu_py} tests={len(selected)} mext={int(has_ext)} "
            f"ext_dir={ext_dir or 'none'}"
        ),
        *skip_notes,
    ]
    for rel in selected:
        rc, dt_one, out_one = _pkg.run_captured(
            [tpu_py, os.path.join(repo, rel)], cwd=repo, env=env
        )
        logs.append(f"--- {rel} (rc={rc}, {dt_one:.1f}s) ---\n{out_one.rstrip()}")
        if rc != 0:
            return rc, _pkg.time.monotonic() - t0, "\n".join(logs) + "\n"
    return 0, _pkg.time.monotonic() - t0, "\n".join(logs) + "\n"
