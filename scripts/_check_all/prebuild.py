"""Phase 0 build, GPU memcheck prebuild, and CTest discovery prewarm helpers."""

from __future__ import annotations

import fcntl
import os
import sys
from contextlib import ExitStack, suppress

_pkg = sys.modules[__package__]


def _scripts_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _prebuild(bdir: str, affected_ref: str | None, build_jobs: int) -> tuple[int, bool, bool]:
    """Build required binaries upfront; return `(rc, ran_full, dirty_diff_mismatch)`."""
    if not os.path.isfile(os.path.join(bdir, "build.ninja")):
        print(
            f"ERROR: {bdir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2, False, False
    repo = _pkg.find_repo_root(_scripts_dir())
    if affected_ref is None:
        changed, _lbl, err = _pkg.detect_changed_files(repo)
        if not err:
            rust_stale, _reason = _pkg.rust_bc_staleness(repo, changed)
            if rust_stale:
                rc_rust = _pkg.rebuild_rust_bc(repo)
                if rc_rust != 0:
                    return rc_rust, True, False
        rc = _pkg.subprocess.run(
            ["cmake", "--build", bdir, "-j", str(build_jobs)], check=False
        ).returncode
        return rc, True, False

    raw_ref = None if affected_ref == "auto" else affected_ref
    eff_ref, force_full, drift_reason = _pkg.compute_effective_affected_ref(repo, bdir, raw_ref)
    plan = _pkg.resolve_affected_ctests(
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
        rc = _pkg.subprocess.run(
            ["cmake", "--build", bdir, "-j", str(build_jobs)], check=False
        ).returncode
        return rc, True, plan.dirty_diff_mismatch
    targets = sorted(plan.affected_bins)
    if not targets:
        return 0, False, plan.dirty_diff_mismatch
    rc = _pkg.subprocess.run(
        ["ninja", "-C", bdir, "-j", str(build_jobs), *targets], check=False
    ).returncode
    if rc != 0:
        return rc, False, plan.dirty_diff_mismatch
    plan2 = _pkg.resolve_affected_ctests(
        repo,
        bdir,
        eff_ref,
        auto_rebuild_rust=False,
        allow_comment_only_skip=not plan.dirty_diff_mismatch,
    )
    if plan2.run_all:
        rc = _pkg.subprocess.run(
            ["cmake", "--build", bdir, "-j", str(build_jobs)], check=False
        ).returncode
        return rc, True, plan.dirty_diff_mismatch or plan2.dirty_diff_mismatch
    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
    if extra_bins:
        rc = _pkg.subprocess.run(
            ["ninja", "-C", bdir, "-j", str(build_jobs), *extra_bins], check=False
        ).returncode
        return rc, False, plan.dirty_diff_mismatch or plan2.dirty_diff_mismatch
    return 0, False, plan.dirty_diff_mismatch or plan2.dirty_diff_mismatch


def _memcheck_gpu_bins(bdir: str, assets_dir: str, full: bool) -> list[str]:
    """Return sorted build-dir-relative GPU memcheck targets (excluding CPU-only targets)."""
    jobs = _pkg._build_sanitizer_jobs(bdir, assets_dir, full)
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
    mc_bins = _pkg._memcheck_gpu_bins(bdir, assets_dir, full)
    if not mc_bins:
        return 0
    if affected_ref is None:
        return _pkg.subprocess.run(
            ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *mc_bins], check=False
        ).returncode

    repo = _pkg.find_repo_root(_scripts_dir())
    raw_ref = None if affected_ref == "auto" else affected_ref
    mc_eff_ref, mc_force_full, _mc_reason = _pkg.compute_effective_affected_ref(
        repo, mc_bdir, raw_ref
    )
    if mc_force_full:
        return _pkg.subprocess.run(
            ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *mc_bins], check=False
        ).returncode
    plan = _pkg.resolve_affected_binaries(repo, mc_bdir, mc_bins, raw_ref, auto_rebuild_rust=False)
    targets = mc_bins if plan.run_all else sorted(plan.affected_bins)
    if not targets:
        print(
            "[check-all] Phase 0b: 0 GPU memcheck binaries affected — skipping memcheck build",
            flush=True,
        )
        return 0
    rc = _pkg.subprocess.run(
        ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *targets], check=False
    ).returncode
    if rc != 0:
        return rc
    if not plan.run_all:
        plan2 = _pkg.resolve_affected_binaries(
            repo,
            mc_bdir,
            mc_bins,
            mc_eff_ref,
            auto_rebuild_rust=False,
            allow_comment_only_skip=not plan.dirty_diff_mismatch,
        )
        extra = mc_bins if plan2.run_all else sorted(plan2.affected_bins - plan.affected_bins)
        if extra:
            return _pkg.subprocess.run(
                ["ninja", "-C", mc_bdir, "-j", str(build_jobs), *extra], check=False
            ).returncode
    return 0


def _prewarm_ctest_discovery(bdir: str) -> None:
    """Run `ctest -N` once serially so PRE_TEST `*_tests.cmake` writes never race Phase 1."""
    if not os.path.isfile(os.path.join(bdir, "CTestTestfile.cmake")):
        return
    ctest_bin = _pkg.shutil.which("ctest")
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
            _pkg.subprocess.run(
                [ctest_bin, "--test-dir", bdir, "-N"],
                stdout=_pkg.subprocess.DEVNULL,
                stderr=_pkg.subprocess.DEVNULL,
                check=False,
            )
