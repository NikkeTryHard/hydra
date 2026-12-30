"""Script-test execution and non-CTest affected-scope resolution gates."""

from __future__ import annotations

import os
import sys

_pkg = sys.modules[__package__]


def _run_script_tests(repo: str) -> tuple[int, float, str]:
    """Run CPU-only script unit tests (`pytest -q scripts/cluster legacy/cluster`)."""
    cmd = [sys.executable, "-m", "pytest", "-q", "scripts/cluster", "legacy/cluster"]
    return _pkg.run_captured(cmd, cwd=repo)


def _resolve_non_ctest_scope(
    repo: str,
    bdir: str,
    affected_ref: str | None,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Return `(run_scripts, tpu_py_tests, tpu_host_bins)` respecting `--affected` when active."""
    if affected_ref is None:
        return True, _pkg.TPU_CPU_CORE_TESTS, _pkg.TPU_HOST_TEST_BINS
    ref = None if affected_ref == "auto" else affected_ref
    eff_ref, force_full, _drift_reason = _pkg.compute_effective_affected_ref(repo, bdir, ref)
    if force_full:
        return (
            True,
            tuple(sorted((*_pkg.TPU_CPU_CORE_TESTS, *_pkg.TPU_CPU_EXT_TESTS))),
            _pkg.TPU_HOST_TEST_BINS,
        )
    changed, _lbl, err = _pkg.detect_changed_files(repo, eff_ref)
    if err:
        return (
            True,
            tuple(sorted((*_pkg.TPU_CPU_CORE_TESTS, *_pkg.TPU_CPU_EXT_TESTS))),
            _pkg.TPU_HOST_TEST_BINS,
        )
    if any(_pkg._global_trigger_reason(rel) is not None for rel in changed):
        run_scripts, tpu_py_tests, _ = _pkg.resolve_affected_non_ctest(changed, run_all=True)
        return run_scripts, tpu_py_tests, _pkg.resolve_affected_tpu_host_bins(changed, run_all=True)
    run_scripts_dir, direct_tpu_tests, _ = _pkg.resolve_affected_non_ctest(changed)
    if os.path.isfile(os.path.join(bdir, "build.ninja")):
        plan = _pkg.resolve_affected_ctests(repo, bdir, ref, auto_rebuild_rust=False)
        tpu_tests = (
            tuple(sorted(set(plan.affected_tpu_tests) | set(direct_tpu_tests)))
            if plan.run_all
            else plan.affected_tpu_tests
        )
        return plan.affected_script_tests, tpu_tests, plan.affected_tpu_host_bins
    return run_scripts_dir, direct_tpu_tests, _pkg.resolve_affected_tpu_host_bins(changed)
