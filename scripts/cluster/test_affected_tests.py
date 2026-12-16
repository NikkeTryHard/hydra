"""Unit and integration tests for exact Ninja + Git diff affected-test resolution."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _affected_tests import (  # noqa: E402
    _bfs_reachable,
    _is_inactive_arch_file,
    _parse_porcelain_z,
    build_ctest_regex,
    parse_ninja_deps,
    parse_ninja_graph,
    resolve_affected_binaries,
    resolve_affected_ctests,
)
from run_test_fast import _extract_user_regex  # noqa: E402


def test_parse_porcelain_z_handles_renames_deletes_untracked_and_spaces() -> None:
    raw = (
        b" M hydra3_cpp/tests/gtest_v72_rl.cu\0"
        b"R  new name.hpp\0old name.hpp\0"
        b" D mahcu/include/gone.hpp\0"
        b"?? scripts/new_tool.py\0"
    )
    assert _parse_porcelain_z(raw) == [
        "hydra3_cpp/tests/gtest_v72_rl.cu",
        "mahcu/include/gone.hpp",
        "new name.hpp",
        "old name.hpp",
        "scripts/new_tool.py",
    ]


def test_parse_ninja_deps_normalizes_relative_and_filters_system_headers() -> None:
    deps_txt = (
        "hydra3_cpp/CMakeFiles/a.dir/foo.cu.o: #deps 3, deps mtime 1 (VALID)\n"
        "    ../../hydra3_cpp/cuda/foo.cu\n"
        "    ../../hydra3_cpp/include/hydra3/bar.hpp\n"
        "    /usr/include/stdio.h\n\n"
    )
    out, valid = parse_ninja_deps(deps_txt, "/repo", "/repo/build/hydra3")
    assert out == {
        "hydra3_cpp/cuda/foo.cu": {"hydra3_cpp/CMakeFiles/a.dir/foo.cu.o"},
        "hydra3_cpp/include/hydra3/bar.hpp": {"hydra3_cpp/CMakeFiles/a.dir/foo.cu.o"},
    }
    assert valid == {"hydra3_cpp/CMakeFiles/a.dir/foo.cu.o"}


def test_parse_ninja_graph_and_bfs_transitivity() -> None:
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="a.cu.o"]\n'
        '"0x2" [label="rule" shape=ellipse]\n'
        '"0x3" [label="libfoo.a"]\n'
        '"0x4" [label="hydra3_cpp/test_bin"]\n'
        '"0x5" [label="hydra3_cpp/unrelated_bin"]\n'
        '"0x1" -> "0x2" [arrowhead=none]\n'
        '"0x2" -> "0x3"\n'
        '"0x3" -> "0x4"\n'
        "}\n"
    )
    lbl_to_ids, fwd = parse_ninja_graph(graph_txt)
    reach = _bfs_reachable(lbl_to_ids["a.cu.o"], fwd)
    assert lbl_to_ids["hydra3_cpp/test_bin"].issubset(reach)
    assert not lbl_to_ids["hydra3_cpp/unrelated_bin"].issubset(reach)


def test_build_ctest_regex_uses_kwsys_capturing_group_and_escapes_dots() -> None:
    rx = build_ctest_regex(["v72_rl.V72Rl.Foo", "mahcu_selftest"])
    assert rx == r"^(v72_rl\.V72Rl\.Foo|mahcu_selftest)$"
    assert "(?:" not in rx


def test_extract_user_regex_supports_all_ctest_forms() -> None:
    assert _extract_user_regex(["-V", "-R", "v72_rl", "--repeat", "2"]) == (
        ["-V", "--repeat", "2"],
        "v72_rl",
    )
    assert _extract_user_regex(["--tests-regex=foo|bar"]) == ([], "foo|bar")
    assert _extract_user_regex(["-Rv72"]) == ([], "v72")


def test_inactive_arch_check_respects_configured_cuda_archs() -> None:
    assert _is_inactive_arch_file("hydra3_cpp/cuda/v71/arch/h100/foo.cuh", "120") is True
    assert _is_inactive_arch_file("hydra3_cpp/cuda/v71/arch/h100/foo.cuh", "90a") is False
    assert _is_inactive_arch_file("hydra3_cpp/cuda/v72/arch/gh200/foo.cuh", "90a;120a") is False
    assert _is_inactive_arch_file("hydra3_cpp/cuda/v71/arch/a100/foo.cuh", "120") is True
    assert _is_inactive_arch_file("hydra3_cpp/cuda/v71/arch/a100/foo.cuh", "80") is False
    assert _is_inactive_arch_file("hydra3_cpp/cuda/v71/arch/h100/foo.cuh", "") is False


def test_resolve_affected_fails_safe_on_global_triggers(monkeypatch, tmp_path: Path) -> None:
    for path in (
        "CMakeLists.txt",
        "tests/fixtures/policy_v2_fixture.safetensors",
        "scripts/gen_build_info.py",
    ):
        monkeypatch.setattr(
            "_affected_tests.detect_changed_files",
            lambda _r, _b, p=path: ([p], "working-tree", None),
        )
        plan = resolve_affected_binaries(str(tmp_path), str(tmp_path / "b"), ["bin_a", "bin_b"])
        assert plan.run_all is True
        assert plan.affected_bins == frozenset({"bin_a", "bin_b"})


def test_resolve_affected_real_build_graph_and_live_ctest_regex(monkeypatch) -> None:
    bdir = ROOT / "build" / "hydra3"
    if not (bdir / "build.ninja").is_file():
        return
    # Single test TU should affect only its own binary + hygiene AND compile in real CTest.
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (["hydra3_cpp/tests/gtest_v72_search_r34.cu"], "mock", None),
    )
    plan = resolve_affected_ctests(str(ROOT), str(bdir))
    assert not plan.run_all
    assert plan.affected_bins == frozenset({"hydra3_cpp/hydra3_gtest_v72_search_r34"})
    assert "hydra3_code_hygiene" in plan.affected_ctests
    assert "hydra3_v72_search_r34_zero_spill" in plan.affected_ctests
    assert len(plan.affected_ctests) < 20

    rx = build_ctest_regex(plan.affected_ctests)
    p = subprocess.run(
        ["ctest", "-N", "--no-tests=error", "-R", rx],
        cwd=str(bdir),
        capture_output=True,
        text=True,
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
