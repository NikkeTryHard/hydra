"""Shared constants, process capture, and build environment helpers for check-all."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Mapping

from _affected_tests import TPU_CPU_EXT_TESTS

_pkg = sys.modules[__package__]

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
_TPU_CPP_SRC_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl", ".inc")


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
    headroom_gib = max(1, _pkg.read_effective_headroom_mib() // 1024)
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
    return _pkg._cmake_caches_compatible_for_memcheck(bdir, mc_bdir)


def _resolve_memcheck_build_dir(bdir: str) -> tuple[str | None, bool]:
    """Return `(mc_bdir, is_explicit)` for explicit env var or compatible sibling san-memcheck."""
    mc_env = os.environ.get("HYDRA3_MEMCHECK_BUILD_DIR", "").strip()
    if mc_env.lower() in ("0", "off", "no", "false"):
        return None, False
    if mc_env:
        mc_bdir = os.path.abspath(mc_env)
        if os.path.realpath(mc_bdir) == os.path.realpath(bdir):
            return None, False
        if not _pkg._memcheck_cache_matches(bdir, mc_bdir):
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
        and _pkg._memcheck_cache_matches(bdir, cand)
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
