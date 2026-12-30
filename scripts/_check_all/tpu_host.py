"""TPU C++ build-target discovery, prebuild, and host test binary execution."""

from __future__ import annotations

import glob
import os
import sys
from collections.abc import Sequence

from _affected_tests import TPU_HOST_TEST_BINS

_pkg = sys.modules[__package__]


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
    for cand in _pkg._tpu_build_dir_candidates(repo):
        if _pkg._is_cmake_configured(cand):
            return cand
    return None


def _tpu_cmake_has_target(tpu_bdir: str, target: str) -> bool:
    if os.path.isfile(os.path.join(tpu_bdir, "build.ninja")):
        try:
            p = _pkg.subprocess.run(
                ["ninja", "-C", tpu_bdir, "-t", "query", target],
                stdout=_pkg.subprocess.DEVNULL,
                stderr=_pkg.subprocess.DEVNULL,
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
                if fn != "CMakeLists.txt" and not fn.endswith(_pkg._TPU_CPP_SRC_EXTS):
                    continue
                try:
                    mtime_ns = os.stat(os.path.join(cur, fn)).st_mtime_ns
                except OSError:
                    continue
                newest = max(newest, mtime_ns)
    return newest


def _find_mahcu_tpu_ext_dir(repo: str, preferred_dir: str | None = None) -> str | None:
    if preferred_dir and glob.glob(os.path.join(preferred_dir, f"{_pkg.TPU_EXT_TARGET}*.so")):
        return preferred_dir
    configured = _pkg._find_configured_tpu_build_dir(repo)
    cands = [configured] if configured is not None else _pkg._tpu_build_dir_candidates(repo)
    for cand in cands:
        if cand and glob.glob(os.path.join(cand, f"{_pkg.TPU_EXT_TARGET}*.so")):
            return cand
    return None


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
    configured = _pkg._find_configured_tpu_build_dir(repo)
    if configured:
        candidates.append(os.path.join(configured, bin_name))
    for cand_dir in _pkg._tpu_build_dir_candidates(repo):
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
    tpu_bdir = _pkg._find_configured_tpu_build_dir(repo)
    if tpu_bdir is None:
        print(
            "WARN: [check-all] build/hydra3-tpu is not CMake-configured; skipping TPU C++ prebuild "
            "(configure with `cmake -S hydra3_tpu/cpp -B build/hydra3-tpu -G Ninja`)",
            file=sys.stderr,
            flush=True,
        )
        return 0, None, frozenset()

    tpu_cache = _pkg._read_cmake_cache(tpu_bdir)
    targets: list[str] = []
    if need_ext:
        if _pkg._tpu_cmake_has_target(tpu_bdir, _pkg.TPU_EXT_TARGET):
            targets.append(_pkg.TPU_EXT_TARGET)
        elif _pkg._cmake_bool_is_off(tpu_cache, "HYDRA3_TPU_BUILD_PYTHON"):
            msg = (
                f"{tpu_bdir} has HYDRA3_TPU_BUILD_PYTHON=OFF, disabling {_pkg.TPU_EXT_TARGET} "
                "(reconfigure with -DHYDRA3_TPU_BUILD_PYTHON=ON)"
            )
            if require_tpu_host:
                print(f"ERROR: [check-all] {msg}", file=sys.stderr, flush=True)
                return 2, tpu_bdir, frozenset()
            print(f"WARN: [check-all] {msg}", file=sys.stderr, flush=True)
        else:
            print(
                f"WARN: [check-all] {_pkg.TPU_EXT_TARGET} target is not enabled in {tpu_bdir} "
                "(reconfigure with -DHYDRA3_TPU_BUILD_PYTHON=ON and nanobind to build it)",
                file=sys.stderr,
                flush=True,
            )
    for bname in host_bins:
        if _pkg._tpu_cmake_has_target(tpu_bdir, bname):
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
    rc = _pkg.subprocess.run(cmd, check=False).returncode
    if (
        rc == 0
        and _pkg.TPU_EXT_TARGET in targets
        and not glob.glob(os.path.join(tpu_bdir, f"{_pkg.TPU_EXT_TARGET}*.so"))
    ):
        print(
            f"ERROR: [check-all] built {_pkg.TPU_EXT_TARGET} in {tpu_bdir} but no .so artifact was produced",
            file=sys.stderr,
            flush=True,
        )
        return 2, tpu_bdir, frozenset()
    return rc, tpu_bdir, frozenset(targets) if rc == 0 else frozenset()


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
    t0 = _pkg.time.monotonic()
    newest_src = (
        0
        if all(bname in built_tpu_targets for bname in host_bins)
        else _pkg._newest_tpu_cpp_source_mtime_ns(repo)
    )
    abs_assets = os.path.abspath(assets_dir)
    logs: list[str] = []
    missing: list[str] = []
    stale: list[str] = []

    for bname in host_bins:
        tpu_bin, is_explicit_env = _pkg._find_tpu_host_bin(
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
        rc_one, dt_one, out_one = _pkg.run_captured([tpu_bin, abs_assets], cwd=repo)
        logs.append(f"--- {bname} ({tpu_bin}, rc={rc_one}, {dt_one:.1f}s) ---\n{out_one.rstrip()}")
        if rc_one != 0:
            return rc_one, _pkg.time.monotonic() - t0, "\n".join(logs) + "\n"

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
            return 2, _pkg.time.monotonic() - t0, "\n".join(logs) + "\n"
        print(f"WARN: [check-all] {msg}", file=sys.stderr, flush=True)
        logs.append(f"WARN: {msg}")
    return 0, _pkg.time.monotonic() - t0, "\n".join(logs) + "\n"
