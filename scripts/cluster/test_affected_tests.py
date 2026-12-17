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
    TPU_CPU_CORE_TESTS,
    TPU_CPU_EXT_TESTS,
    TPU_HOST_TEST_BINS,
    _bfs_reachable,
    _gtest_filter_matches,
    _is_inactive_arch_file,
    _parse_porcelain_z,
    build_ctest_regex,
    detect_changed_files,
    is_comment_or_ws_only_cpp_diff,
    is_rust_bc_source,
    narrow_gtest_cases_for_diff,
    parse_ninja_deps,
    parse_ninja_graph,
    resolve_affected_binaries,
    resolve_affected_ctests,
    resolve_affected_non_ctest,
    resolve_affected_tpu_host_bins,
    rust_bc_staleness,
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


def _git(repo: Path, *args: str) -> str:
    p = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return p.stdout


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    for rel, content in files.items():
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial")


def test_is_comment_or_ws_only_cpp_diff_true_cases() -> None:
    pre = (
        "// old header doc\n"
        "#pragma once\n"
        "#define KEEP_MACRO(x) \\\n"
        "    ((x) + 1)\n"
        "int add(int a, int b) {\n"
        "    /* block */\n"
        "    return a + b + 1'000'000;\n"
        "}\n"
    )
    post = (
        "// updated multi-line\r\n"
        "// doc comment\r\n"
        "#pragma once\r\n"
        "#define KEEP_MACRO(x) \\\r\n"
        "    ((x) + 1)\r\n"
        "\r\n"
        "int add(\r\n"
        "    int a,\r\n"
        "    int b) {\r\n"
        "    // inline note\r\n"
        "    return a + b + 1'000'000; /* trailing */\r\n"
        "}\r\n"
    )
    assert is_comment_or_ws_only_cpp_diff(pre, post) is True
    assert is_comment_or_ws_only_cpp_diff("int/*c*/x = 1;\n", "int x = 1;\n") is True


def test_is_comment_or_ws_only_cpp_diff_false_cases() -> None:
    # Real code / operator / token-boundary edits.
    assert is_comment_or_ws_only_cpp_diff("int x = 1;\n", "int x = 2;\n") is False
    assert is_comment_or_ws_only_cpp_diff("int x = a + + b;\n", "int x = a ++ b;\n") is False
    assert is_comment_or_ws_only_cpp_diff("int/*c*/x;\n", "intx;\n") is False
    assert is_comment_or_ws_only_cpp_diff("k<<<1, 2>>>(x);\n", "k<< <1, 2> >>(x);\n") is False

    # String, raw string (containing `//` and `/* */`), and char literal edits.
    assert (
        is_comment_or_ws_only_cpp_diff('const char* s = "a // b";\n', 'const char* s = "a";\n')
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff('const char* s = "hi";\n', 'const char* s = "hi ";\n')
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            'const char* s = R"tag(a // not a comment /* x */)tag";\n',
            'const char* s = R"tag(a)tag";\n',
        )
        is False
    )
    assert is_comment_or_ws_only_cpp_diff("auto c = u8'a';\n", "auto c = u8'b';\n") is False

    # Preprocessor directives: ANY directive line change returns False conservatively.
    assert (
        is_comment_or_ws_only_cpp_diff("#define FOO 1\nint x;\n", "#define FOO 2\nint x;\n")
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            "#define FOO 1 // a\nint x;\n", "#define FOO 1 // b\nint x;\n"
        )
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            "#define FOO(x) \\\n  ((x) + 1)\n",
            "#define FOO(x) \\\n  ((x) + 2)\n",
        )
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            "#ifdef X\na();\n#endif\nb();\n",
            "#ifdef X\na();\nb();\n#endif\n",
        )
        is False
    )

    # Line-spliced `//` comment turning dead code into live code MUST return False.
    assert (
        is_comment_or_ws_only_cpp_diff("// comment \\\nbar();\n", "// comment\nbar();\n") is False
    )
    # Shifted `__LINE__` or malformed literals fail safe to False.
    assert is_comment_or_ws_only_cpp_diff("int n = __LINE__;\n", "\nint n = __LINE__;\n") is False
    assert is_comment_or_ws_only_cpp_diff("/* unterminated", "/* unterminated2") is False


_SAMPLE_GTEST_CU = """#include <gtest/gtest.h>

namespace {

int shared_helper(int v) {
    return v + 1;
}

class MyFixture : public ::testing::Test {
  protected:
    int base_ = 10;
};

TEST(DemoSuite, CaseAlpha) {
    const char* tricky = "brace { inside } string // not comment";
    const char* raw = R"delim(} fake close { // )delim";
    int x = shared_helper(1);
    auto fn = [&](int a) { return a + x; };
    EXPECT_EQ(fn(2), 4);
    (void)tricky;
    (void)raw;
}

TEST(DemoSuite, CaseBeta) {
    int y = shared_helper(5);
    EXPECT_EQ(y, 6);
}

TEST_F(MyFixture, FixtureCase) {
    EXPECT_EQ(base_, 10);
}

TEST_P(ParamSuite, ParamCase) {
    EXPECT_TRUE(true);
}

}  // namespace
"""


def test_narrow_gtest_cases_for_diff_body_only_and_fail_safes(tmp_path: Path) -> None:
    rel = "hydra3_cpp/tests/gtest_demo.cu"
    _init_git_repo(tmp_path, {rel: _SAMPLE_GTEST_CU})
    fpath = tmp_path / rel

    # 1. Edit strictly inside CaseAlpha body -> ONLY DemoSuite.CaseAlpha.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace(
            "EXPECT_EQ(fn(2), 4);", "EXPECT_EQ(fn(2), 4);\n    EXPECT_GT(x, 0);"
        ),
        encoding="utf-8",
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") == ("DemoSuite.CaseAlpha",)

    # 2. Pure insertion right after opening `{` and edit in CaseBeta -> sorted 2 cases.
    two_edit = _SAMPLE_GTEST_CU.replace(
        "TEST(DemoSuite, CaseAlpha) {\n",
        "TEST(DemoSuite, CaseAlpha) {\n    int extra = 0; (void)extra;\n",
    ).replace("EXPECT_EQ(y, 6);", "EXPECT_NE(y, 0);")
    fpath.write_text(two_edit, encoding="utf-8")
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") == (
        "DemoSuite.CaseAlpha",
        "DemoSuite.CaseBeta",
    )

    # 3. Edit strictly inside TEST_F body -> MyFixture.FixtureCase.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_EQ(base_, 10);", "EXPECT_GE(base_, 10);"), encoding="utf-8"
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") == ("MyFixture.FixtureCase",)

    # 4. Edit inside TEST_P body -> fail-safe None (runtime name carries Inst/ prefix).
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_TRUE(true);", "EXPECT_FALSE(false);"), encoding="utf-8"
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 5. Edit in shared helper -> fail-safe None.
    fpath.write_text(_SAMPLE_GTEST_CU.replace("return v + 1;", "return v + 2;"), encoding="utf-8")
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 6. Edit in #include -> fail-safe None.
    fpath.write_text("#include <cstdint>\n" + _SAMPLE_GTEST_CU, encoding="utf-8")
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 7. Edit in fixture class -> fail-safe None.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("int base_ = 10;", "int base_ = 20;"), encoding="utf-8"
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 8. Adding `#define` or `#undef` EVEN INSIDE a TEST body -> fail-safe None.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace(
            "int y = shared_helper(5);", "#define LEAKY 1\n    int y = shared_helper(5);"
        ),
        encoding="utf-8",
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 9. Renaming a TEST header -> fail-safe None.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("TEST(DemoSuite, CaseBeta)", "TEST(DemoSuite, CaseBetaRenamed)"),
        encoding="utf-8",
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None


def test_gtest_filter_matches_exact_and_negative_batches() -> None:
    assert _gtest_filter_matches("DemoSuite.CaseAlpha", "DemoSuite.CaseAlpha") is True
    assert _gtest_filter_matches("DemoSuite.CaseBeta", "DemoSuite.CaseAlpha") is False
    assert (
        _gtest_filter_matches("-DemoSuite.Heavy1:DemoSuite.Heavy2", "DemoSuite.CaseAlpha") is True
    )
    assert _gtest_filter_matches("-DemoSuite.Heavy1:DemoSuite.Heavy2", "DemoSuite.Heavy1") is False
    assert _gtest_filter_matches("DemoSuite.*", "DemoSuite.CaseAlpha") is True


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

    # Core TPU file triggers core TPU Python suite; run_all includes ext only if ext touched.
    _, tpu_tests, _ = resolve_affected_non_ctest(["hydra3_tpu/hydra3_tpu/model.py"])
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


def test_resolve_affected_ctests_not_built_zero_spill_and_other_guards(
    monkeypatch, tmp_path: Path
) -> None:
    bdir = tmp_path / "b"
    bdir.mkdir()

    # _NOT_BUILT PRE_TEST target must fail safe immediately.
    monkeypatch.setattr(
        "_affected_tests.subprocess.run",
        lambda cmd, *a, **kw: subprocess.CompletedProcess(
            cmd,
            0,
            stdout='{"tests": [{"name": "v72_rl_NOT_BUILT", "command": ["false"]}]}',
            stderr="",
        ),
    )
    plan_nb = resolve_affected_ctests(str(tmp_path), str(bdir))
    assert plan_nb.run_all is True and "PRE_TEST" in plan_nb.reason

    # check_zero_spill.py triggers zero_spill tests; unrecognized non-binary tests stay fail-safe.
    bin_path = bdir / "bin_a"
    ctest_json = (
        '{"tests": ['
        f'{{"name": "demo_zero_spill", "command": ["python3", "scripts/check_zero_spill.py", "{bin_path}"]}},'
        '{"name": "custom_misc_ctest", "command": ["bash", "-c", "true"]},'
        '{"name": "hydra3_code_hygiene", "command": ["python3", "scripts/check_code_hygiene.py"]}'
        "]}"
    )
    monkeypatch.setattr(
        "_affected_tests.subprocess.run",
        lambda cmd, *a, **kw: subprocess.CompletedProcess(cmd, 0, stdout=ctest_json, stderr=""),
    )
    from _affected_tests import AffectedPlan

    monkeypatch.setattr(
        "_affected_tests.resolve_affected_binaries",
        lambda *a, **kw: AffectedPlan(
            False, "0 binaries", "mock", ("scripts/check_zero_spill.py",), frozenset()
        ),
    )
    plan_zs = resolve_affected_ctests(str(tmp_path), str(bdir))
    assert not plan_zs.run_all
    assert set(plan_zs.affected_ctests) == {
        "custom_misc_ctest",
        "demo_zero_spill",
        "hydra3_code_hygiene",
    }
