from __future__ import annotations

from pathlib import Path

from _affected_tests import (
    _bfs_reachable,
    _is_inactive_arch_file,
    _parse_porcelain_z,
    build_ctest_regex,
    parse_ninja_deps,
    parse_ninja_graph,
    resolve_affected_binaries,
)
from run_test_fast import _extract_user_regex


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
