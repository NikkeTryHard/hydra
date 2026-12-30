from __future__ import annotations

import os
import subprocess
from pathlib import Path

from _affected_tests import (
    TPU_CPU_CORE_TESTS,
    TPU_CPU_EXT_TESTS,
    TPU_HOST_TEST_BINS,
    detect_changed_files,
    is_rust_bc_source,
    resolve_affected_binaries,
    resolve_affected_ctests,
    resolve_affected_non_ctest,
    resolve_affected_tpu_host_bins,
    rust_bc_staleness,
)
from _affected_tests_common import _SAMPLE_GTEST_CU, _git, _init_git_repo


def test_subfile_layers_integrate_with_resolve_affected_binaries_and_ctests(
    monkeypatch, tmp_path: Path
) -> None:
    hdr_rel = "hydra3_cpp/include/hydra3/demo.hpp"
    test_rel = "hydra3_cpp/tests/gtest_demo.cu"
    _init_git_repo(
        tmp_path,
        {
            hdr_rel: "// doc\n#pragma once\ninline int demo_fn() { return 1; }\n",
            test_rel: _SAMPLE_GTEST_CU,
        },
    )
    bdir = tmp_path / "build" / "hydra3"
    bin_rel = "hydra3_cpp/hydra3_gtest_demo"
    (bdir / "hydra3_cpp").mkdir(parents=True, exist_ok=True)
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    (bdir / bin_rel).write_text("elf", encoding="utf-8")

    deps_txt = (
        "obj/gtest_demo.cu.o: #deps 2, deps mtime 1 (VALID)\n"
        f"    {tmp_path / test_rel}\n"
        f"    {tmp_path / hdr_rel}\n\n"
    )
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="obj/gtest_demo.cu.o"]\n'
        f'"0x2" [label="{bin_rel}"]\n'
        '"0x1" -> "0x2"\n'
        "}\n"
    )
    ctest_payload = (
        '{"tests": ['
        f'{{"name": "demo.DemoSuite.CaseAlpha", "command": ["{bdir / bin_rel}", "--gtest_filter=DemoSuite.CaseAlpha"]}},'
        f'{{"name": "demo.DemoSuite.CaseBeta", "command": ["{bdir / bin_rel}", "--gtest_filter=DemoSuite.CaseBeta"]}},'
        f'{{"name": "demo_zero_spill", "command": ["python3", "scripts/check_zero_spill.py", "{bdir / bin_rel}"]}},'
        '{"name": "hydra3_code_hygiene", "command": ["python3", "scripts/check_code_hygiene.py"]}'
        "]}"
    )

    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            out = deps_txt if "deps" in cmd else graph_txt
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=ctest_payload, stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", fake_run)

    # Case A: Comment-only edit in header -> 0 GPU binaries, hygiene STILL runs.
    (tmp_path / hdr_rel).write_text(
        "// updated doc comment\n#pragma once\ninline int demo_fn() { return 1; }\n",
        encoding="utf-8",
    )
    plan_cmt = resolve_affected_ctests(str(tmp_path), str(bdir))
    assert not plan_cmt.run_all
    assert plan_cmt.affected_bins == frozenset()
    assert plan_cmt.affected_gtest_filters == {}
    assert plan_cmt.affected_ctests == ("hydra3_code_hygiene",)

    # Case B: Comment-only edit in header + single TEST body edit -> narrowed to CaseAlpha ONLY!
    (tmp_path / test_rel).write_text(
        _SAMPLE_GTEST_CU.replace(
            "EXPECT_EQ(fn(2), 4);", "EXPECT_EQ(fn(2), 4); /* edit */\n    EXPECT_TRUE(true);"
        ),
        encoding="utf-8",
    )
    plan_narrow = resolve_affected_ctests(str(tmp_path), str(bdir))
    assert not plan_narrow.run_all
    assert plan_narrow.affected_bins == frozenset({bin_rel})
    assert plan_narrow.affected_gtest_filters == {bin_rel: ("DemoSuite.CaseAlpha",)}
    assert plan_narrow.affected_ctests == (
        "demo.DemoSuite.CaseAlpha",
        "demo_zero_spill",
        "hydra3_code_hygiene",
    )

    # Case C: Semantic header edit alongside TEST body edit -> full binary (no gtest filter)!
    (tmp_path / hdr_rel).write_text(
        "// updated\n#pragma once\ninline int demo_fn() { return 2; }\n",
        encoding="utf-8",
    )
    plan_full = resolve_affected_ctests(str(tmp_path), str(bdir))
    assert not plan_full.run_all
    assert plan_full.affected_bins == frozenset({bin_rel})
    assert plan_full.affected_gtest_filters == {}
    assert "demo.DemoSuite.CaseAlpha" in plan_full.affected_ctests
    assert "demo.DemoSuite.CaseBeta" in plan_full.affected_ctests


def test_rust_bc_source_and_staleness_and_missing_lib_guard(monkeypatch, tmp_path: Path) -> None:
    assert is_rust_bc_source("native/bc/src/lib.rs") is True
    assert is_rust_bc_source("native/bc/Cargo.toml") is True
    assert is_rust_bc_source("native/bc/Cargo.lock") is True
    assert is_rust_bc_source("native/bc/target/release/libhydra3_bc.a") is False
    assert is_rust_bc_source("hydra3_cpp/src/foo.cpp") is False

    manifest = tmp_path / "native" / "bc" / "Cargo.toml"
    rs_file = tmp_path / "native" / "bc" / "src" / "lib.rs"
    lib_file = tmp_path / "native" / "bc" / "target" / "release" / "libhydra3_bc.a"
    manifest.parent.mkdir(parents=True)
    rs_file.parent.mkdir(parents=True)
    manifest.write_text("[package]\nname='bc'\n", encoding="utf-8")
    rs_file.write_text("pub fn f() {}\n", encoding="utf-8")

    # Missing archive -> stale.
    stale, reason = rust_bc_staleness(str(tmp_path), ["native/bc/src/lib.rs"])
    assert stale is True and "missing" in reason

    # Archive newer than source -> fresh.
    lib_file.parent.mkdir(parents=True)
    lib_file.write_bytes(b"!<arch>\n")
    old_ns = os.stat(lib_file).st_mtime_ns - 5_000_000_000
    os.utime(rs_file, ns=(old_ns, old_ns))
    stale, _ = rust_bc_staleness(str(tmp_path), ["native/bc/src/lib.rs"])
    assert stale is False

    # Source newer than archive -> stale.
    new_ns = os.stat(lib_file).st_mtime_ns + 5_000_000_000
    os.utime(rs_file, ns=(new_ns, new_ns))
    stale, reason = rust_bc_staleness(str(tmp_path), ["native/bc/src/lib.rs"])
    assert stale is True and "newer" in reason

    # Deleted Rust source -> stale.
    stale, reason = rust_bc_staleness(str(tmp_path), ["native/bc/src/deleted.rs"])
    assert stale is True and "deleted/moved" in reason

    # Missing libhydra3_bc.a node in Ninja graph -> fail-safe run_all=True.
    bdir = tmp_path / "b"
    bdir.mkdir()
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (["native/bc/src/lib.rs"], "mock", None),
    )
    monkeypatch.setattr(
        "_affected_tests.subprocess.run",
        lambda cmd, *a, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout='digraph ninja {\n"0x1" [label="bin_a"]\n}\n', stderr=""
        ),
    )
    plan = resolve_affected_binaries(str(tmp_path), str(bdir), ["bin_a"], auto_rebuild_rust=False)
    assert plan.run_all is True
    assert plan.needs_rust_rebuild is True
    assert "Rust static lib node absent" in plan.reason


def test_header_soundness_guards_unbuilt_target_and_incomplete_deps(
    monkeypatch, tmp_path: Path
) -> None:
    bdir = tmp_path / "b"
    bdir.mkdir()
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (["hydra3_cpp/include/hydra3/foo.hpp"], "mock", None),
    )

    graph_txt = (
        'digraph ninja {\n"0x1" [label="a.cu.o"]\n"0x2" [label="bin_a"]\n"0x1" -> "0x2"\n}\n'
    )
    monkeypatch.setattr(
        "_affected_tests.subprocess.run",
        lambda cmd, *a, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout=("" if "deps" in cmd else graph_txt), stderr=""
        ),
    )

    # Guard 1: header changed with unbuilt target binary -> fail safe.
    plan_missing = resolve_affected_binaries(str(tmp_path), str(bdir), ["bin_a"])
    assert plan_missing.run_all is True
    assert "unbuilt target" in plan_missing.reason

    # Guard 2: binary exists on disk, but `.o` lacks VALID entry in `.ninja_deps` -> fail safe.
    (bdir / "bin_a").write_text("elf", encoding="utf-8")
    plan_unindexed = resolve_affected_binaries(str(tmp_path), str(bdir), ["bin_a"])
    assert plan_unindexed.run_all is True
    assert "incomplete .ninja_deps" in plan_unindexed.reason


def test_tpu_host_and_non_ctest_resolution() -> None:
    assert resolve_affected_tpu_host_bins(["hydra3_tpu/cpp/mahcu_tpu_pool.hpp"]) == (
        "test_mahcu_tpu_host",
    )
    assert resolve_affected_tpu_host_bins(["hydra3_tpu/cpp/ext_mortal_tpu.hpp"]) == (
        "test_ext_mortal_host",
    )
    assert resolve_affected_tpu_host_bins(["hydra3_tpu/cpp/ext_epsilon_tpu.hpp"]) == (
        "test_ext_epsilon_host",
    )
    assert resolve_affected_tpu_host_bins(["mahcu/include/mahcu/state.hpp"]) == TPU_HOST_TEST_BINS
    assert resolve_affected_tpu_host_bins(["README.md"], run_all=True) == TPU_HOST_TEST_BINS

    script_hit, tpu_tests, host_hit = resolve_affected_non_ctest(["scripts/run_lint_all.py"])
    assert script_hit is True and tpu_tests == () and host_hit is False

    # Host-only C++ test source triggers host bin, not TPU Python tests.
    script_hit, tpu_tests, host_hit = resolve_affected_non_ctest(
        ["hydra3_tpu/cpp/test_mahcu_tpu_host.cpp"]
    )
    assert script_hit is False and tpu_tests == () and host_hit is True

    # Nanobind wrapper triggers both core and ext TPU Python suites.
    script_hit, tpu_tests, host_hit = resolve_affected_non_ctest(
        ["hydra3_tpu/cpp/mahcu_tpu_nb.cpp"]
    )
    assert script_hit is False and host_hit is True
    assert set(tpu_tests) == set(TPU_CPU_CORE_TESTS) | set(TPU_CPU_EXT_TESTS)

    # Ext-only file triggers only ext TPU Python suite.
    _, tpu_tests, _ = resolve_affected_non_ctest(["hydra3_tpu/hydra3_tpu/ext/mortal.py"])
    assert tpu_tests == TPU_CPU_EXT_TESTS

    # Shared core + ext files trigger both core and ext TPU Python suites.
    all_core_ext = set(TPU_CPU_CORE_TESTS) | set(TPU_CPU_EXT_TESTS)
    for shared_rel in (
        "hydra3_tpu/cpp/mahcu_tpu_pool.hpp",
        "hydra3_tpu/cpp/mahcu_tpu_wire.hpp",
        "mahcu/include/mahcu/state.hpp",
        "mahcu/src/engine.cpp",
        "mahcu/assets/shanten.bin",
        "hydra3_tpu/hydra3_tpu/config/constants.py",
        "hydra3_tpu/hydra3_tpu/model/stem.py",
        "hydra3_tpu/hydra3_tpu/safetensors_io/specs.py",
    ):
        _, tpu_tests, _ = resolve_affected_non_ctest([shared_rel])
        assert set(tpu_tests) == all_core_ext, shared_rel

    # Core-only TPU file triggers core TPU Python suite; run_all includes ext only if ext touched.
    _, tpu_tests, _ = resolve_affected_non_ctest(["hydra3_tpu/hydra3_tpu/rl_loss/privq.py"])
    assert tpu_tests == tuple(sorted(TPU_CPU_CORE_TESTS))
    script_all, tpu_all, host_all = resolve_affected_non_ctest(["README.md"], run_all=True)
    assert script_all is True and tpu_all == TPU_CPU_CORE_TESTS and host_all is True


def test_detect_changed_files_root_clean_range_and_worktree(tmp_path: Path) -> None:
    _init_git_repo(tmp_path, {"a.txt": "1\n"})
    # Root commit fallback on clean worktree.
    changed, label, err = detect_changed_files(str(tmp_path))
    assert err is None and label == "HEAD(root)" and changed == ["a.txt"]

    # Second commit -> clean worktree falls back to HEAD~1..HEAD.
    (tmp_path / "b.txt").write_text("2\n", encoding="utf-8")
    _git(tmp_path, "add", "b.txt")
    _git(tmp_path, "commit", "-q", "-m", "second")
    changed, label, err = detect_changed_files(str(tmp_path))
    assert err is None and label == "HEAD~1..HEAD" and changed == ["b.txt"]

    # Explicit A..B range.
    changed, label, err = detect_changed_files(str(tmp_path), "HEAD~1..HEAD")
    assert err is None and label == "HEAD~1..HEAD" and changed == ["b.txt"]

    # Explicit base ref includes both tracked edits and untracked files.
    (tmp_path / "c.txt").write_text("3\n", encoding="utf-8")
    changed, label, err = detect_changed_files(str(tmp_path), "HEAD~1")
    assert err is None and label == "HEAD~1..WORKTREE" and changed == ["b.txt", "c.txt"]
