from __future__ import annotations

import fcntl
import os
import re
import subprocess
from pathlib import Path

from _affected_tests import build_ctest_regex, resolve_affected_ctests
from _affected_tests_common import ROOT, _build_readonly_ctest_shadow


def test_resolve_affected_real_build_graph_and_live_ctest_regex(
    monkeypatch, tmp_path: Path
) -> None:
    bdir = ROOT / "build" / "hydra3"
    if not (bdir / "build.ninja").is_file():
        return

    shadow_dir, all_cached = _build_readonly_ctest_shadow(bdir, tmp_path / "ctest_shadow")
    ctest_cwd = str(shadow_dir) if all_cached else str(bdir)
    real_run = subprocess.run

    def _safe_ctest_run(cmd, *args, **kwargs):
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            if all_cached:
                kwargs = {**kwargs, "cwd": ctest_cwd}
                return real_run(cmd, *args, **kwargs)
            lock_path = bdir / ".ctest_discovery.lock"
            with open(lock_path, "a+", encoding="utf-8") as lock_f:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                return real_run(cmd, *args, **kwargs)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", _safe_ctest_run)

    # Single test TU should affect only its own binary + hygiene AND compile in real CTest.
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (
            ["hydra3_cpp/tests/v72_search_r34/search_r34_ooorasu_rung34_ura.cu"],
            "mock",
            None,
        ),
    )
    plan = resolve_affected_ctests(str(ROOT), str(bdir))
    assert not plan.run_all
    assert plan.affected_bins == frozenset({"hydra3_cpp/hydra3_gtest_v72_search_r34"})
    assert "hydra3_code_hygiene" in plan.affected_ctests
    assert "hydra3_v72_search_r34_zero_spill" in plan.affected_ctests
    assert len(plan.affected_ctests) < 20

    rx = build_ctest_regex(plan.affected_ctests)
    if all_cached:
        p = real_run(
            ["ctest", "-N", "--no-tests=error", "-R", rx],
            cwd=ctest_cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    else:
        with open(bdir / ".ctest_discovery.lock", "a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            p = real_run(
                ["ctest", "-N", "--no-tests=error", "-R", rx],
                cwd=ctest_cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
    assert p.returncode == 0, p.stdout + p.stderr
    m = re.search(r"Total Tests:\s*(\d+)", p.stdout)
    assert m is not None and int(m.group(1)) == len(plan.affected_ctests)

    # Hygiene config changes must trigger hydra3_code_hygiene.
    for cfg in (".clang-format", "scripts/hygiene_legacy_files.txt", ".githooks/pre-commit"):
        monkeypatch.setattr(
            "_affected_tests.detect_changed_files",
            lambda _r, _b, c=cfg: ([c], "mock", None),
        )
        plan_cfg = resolve_affected_ctests(str(ROOT), str(bdir))
        assert not plan_cfg.run_all
        assert "hydra3_code_hygiene" in plan_cfg.affected_ctests

    # Docs-only change should select 0 CTests.
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (["README.md"], "mock", None),
    )
    plan_doc = resolve_affected_ctests(str(ROOT), str(bdir))
    assert not plan_doc.run_all
    assert plan_doc.affected_bins == frozenset()
    assert plan_doc.affected_ctests == ()

    # Unindexed non-existent C++ header must fail safe to full suite.
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (["hydra3_cpp/include/hydra3/deleted_hdr.hpp"], "mock", None),
    )
    plan_del = resolve_affected_ctests(str(ROOT), str(bdir))
    assert plan_del.run_all is True
    assert "unindexed" in plan_del.reason

    assert os.path.isfile(bdir / "build.ninja")
