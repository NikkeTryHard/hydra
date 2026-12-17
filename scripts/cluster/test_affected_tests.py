"""Unit and integration tests for exact Ninja + Git diff affected-test resolution."""

from __future__ import annotations

import fcntl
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
    _read_built_git_sha,
    _scan_directive,
    _tokenize_cpp23,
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
from run_check_all import (  # noqa: E402
    _memcheck_cache_matches,
    _prebuild_tpu,
    _resolve_memcheck_build_dir,
    _resolve_non_ctest_scope,
    _run_tpu_python_tests,
    _tpu_cmake_has_target,
    _tpu_cpu_env,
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


_CTEST_INCLUDE_RE = re.compile(r'^include\("([^"]+)_include\.cmake"\)\s*$')
_CTEST_SUBDIR_RE = re.compile(r'^subdirs\("([^"]+)"\)\s*$')


def _build_readonly_ctest_shadow(bdir: Path, shadow_root: Path) -> tuple[Path, bool]:
    """Mirror `CTestTestfile.cmake` tree using pre-generated `*_tests.cmake` to skip PRE_TEST writes."""
    all_cached = True

    def _copy_dir(src_dir: Path, dst_dir: Path) -> None:
        nonlocal all_cached
        src_tf = src_dir / "CTestTestfile.cmake"
        if not src_tf.is_file():
            return
        dst_dir.mkdir(parents=True, exist_ok=True)
        out_lines: list[str] = []
        for raw_ln in src_tf.read_text(encoding="utf-8", errors="replace").splitlines():
            m_inc = _CTEST_INCLUDE_RE.match(raw_ln.strip())
            if m_inc is not None:
                tests_cmake = Path(f"{m_inc.group(1)}_tests.cmake")
                if tests_cmake.is_file():
                    out_lines.append(f'include("{tests_cmake}")')
                    continue
                all_cached = False
            m_sub = _CTEST_SUBDIR_RE.match(raw_ln.strip())
            if m_sub is not None:
                sub = m_sub.group(1)
                _copy_dir(src_dir / sub, dst_dir / sub)
            out_lines.append(raw_ln)
        (dst_dir / "CTestTestfile.cmake").write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    _copy_dir(bdir, shadow_root)
    return shadow_root, all_cached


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
        lambda _r, _b: (["hydra3_cpp/tests/gtest_v72_search_r34.cu"], "mock", None),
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

    # Shared core + ext files trigger both core and ext TPU Python suites.
    all_core_ext = set(TPU_CPU_CORE_TESTS) | set(TPU_CPU_EXT_TESTS)
    for shared_rel in (
        "hydra3_tpu/cpp/mahcu_tpu_pool.hpp",
        "hydra3_tpu/cpp/mahcu_tpu_wire.hpp",
        "mahcu/include/mahcu/state.hpp",
        "mahcu/src/engine.cpp",
        "mahcu/assets/shanten.bin",
        "hydra3_tpu/hydra3_tpu/config.py",
        "hydra3_tpu/hydra3_tpu/model.py",
        "hydra3_tpu/hydra3_tpu/safetensors_io.py",
    ):
        _, tpu_tests, _ = resolve_affected_non_ctest([shared_rel])
        assert set(tpu_tests) == all_core_ext, shared_rel

    # Core-only TPU file triggers core TPU Python suite; run_all includes ext only if ext touched.
    _, tpu_tests, _ = resolve_affected_non_ctest(["hydra3_tpu/hydra3_tpu/rl_loss.py"])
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


def _write_build_info_gen(bdir: Path, sha: str, *, dirty: bool = False) -> None:
    gen = bdir / "generated" / "build_info_gen.cpp"
    gen.parent.mkdir(parents=True, exist_ok=True)
    gen.write_text(
        "namespace hydra3::detail {\n"
        "namespace {\n"
        f'const char kGitShaBuf[64] = "{sha}";\n'
        "}\n"
        f"extern const bool kGitDirty = {'true' if dirty else 'false'};\n"
        "}\n",
        encoding="utf-8",
    )


def test_p1_har_07_built_sha_drift_dirty_clean_and_corrupt(monkeypatch, tmp_path: Path) -> None:
    test_rel = "hydra3_cpp/tests/gtest_demo.cu"
    _init_git_repo(tmp_path, {test_rel: _SAMPLE_GTEST_CU, "README.md": "v1\n"})
    sha1 = _git(tmp_path, "rev-parse", "HEAD").strip()

    # Commit 2 modifies CaseBeta in gtest_demo.cu.
    (tmp_path / test_rel).write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_EQ(y, 6);", "EXPECT_EQ(y, 7);"),
        encoding="utf-8",
    )
    _git(tmp_path, "add", test_rel)
    _git(tmp_path, "commit", "-q", "-m", "edit CaseBeta")
    sha2 = _git(tmp_path, "rev-parse", "HEAD").strip()

    bdir = tmp_path / "build" / "hydra3"
    bin_rel = "hydra3_cpp/hydra3_gtest_demo"
    (bdir / "hydra3_cpp").mkdir(parents=True, exist_ok=True)
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    (bdir / bin_rel).write_text("elf", encoding="utf-8")
    _write_build_info_gen(bdir, sha1[:10], dirty=True)
    assert _read_built_git_sha(str(bdir)) == sha1[:10]

    deps_txt = f"obj/gtest_demo.cu.o: #deps 1, deps mtime 1 (VALID)\n    {tmp_path / test_rel}\n\n"
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="obj/gtest_demo.cu.o"]\n'
        f'"0x2" [label="{bin_rel}"]\n'
        '"0x1" -> "0x2"\n'
        "}\n"
    )
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", fake_run)

    # 1. Dirty worktree edits ONLY README.md while built_sha lags HEAD -> MUST still catch CaseBeta.
    (tmp_path / "README.md").write_text("v1 dirty\n", encoding="utf-8")
    plan_readme = resolve_affected_binaries(str(tmp_path), str(bdir), [bin_rel])
    assert not plan_readme.run_all
    assert plan_readme.affected_bins == frozenset({bin_rel})
    assert plan_readme.affected_gtest_filters == {bin_rel: ("DemoSuite.CaseBeta",)}

    # 2. Dirty worktree ALSO edits CaseAlpha -> MUST include BOTH CaseAlpha and committed CaseBeta.
    (tmp_path / test_rel).write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_EQ(y, 6);", "EXPECT_EQ(y, 7);").replace(
            "EXPECT_EQ(fn(2), 4);", "EXPECT_EQ(fn(2), 4);\n    EXPECT_GT(x, 0);"
        ),
        encoding="utf-8",
    )
    plan_both = resolve_affected_binaries(str(tmp_path), str(bdir), [bin_rel])
    assert not plan_both.run_all
    assert plan_both.affected_bins == frozenset({bin_rel})
    assert plan_both.affected_gtest_filters == {
        bin_rel: ("DemoSuite.CaseAlpha", "DemoSuite.CaseBeta")
    }

    # 3. Clean worktree 2 commits ahead of built_sha (HEAD~1..HEAD only edits README) -> catches C2.
    _git(tmp_path, "checkout", "--", test_rel)
    (tmp_path / "README.md").write_text("v2\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-q", "-m", "docs only")
    sha3 = _git(tmp_path, "rev-parse", "HEAD").strip()
    plan_clean = resolve_affected_binaries(str(tmp_path), str(bdir), [bin_rel])
    assert not plan_clean.run_all
    assert plan_clean.affected_bins == frozenset({bin_rel})
    assert plan_clean.affected_gtest_filters == {bin_rel: ("DemoSuite.CaseBeta",)}

    # 4. Matching built_sha == HEAD on dirty README -> 0 binaries affected.
    _write_build_info_gen(bdir, sha3)
    (tmp_path / "README.md").write_text("v3 dirty\n", encoding="utf-8")
    plan_synced = resolve_affected_binaries(str(tmp_path), str(bdir), [bin_rel])
    assert not plan_synced.run_all
    assert plan_synced.affected_bins == frozenset()

    # 5. Unreachable or corrupt built_sha -> fail safe run_all=True.
    for bad_sha in ("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", "unknown", ""):
        _write_build_info_gen(bdir, bad_sha)
        plan_bad = resolve_affected_binaries(str(tmp_path), str(bdir), [bin_rel])
        assert plan_bad.run_all is True, bad_sha

    # 6. Non-ancestor built_sha (diverged branch/rebase) -> fail safe run_all=True.
    _git(tmp_path, "checkout", "--", "README.md")
    _git(tmp_path, "checkout", "-q", "-b", "side_branch", sha1)
    (tmp_path / "README.md").write_text("side\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-q", "-m", "side commit")
    side_sha = _git(tmp_path, "rev-parse", "HEAD").strip()
    _git(tmp_path, "checkout", "-q", "-")
    _write_build_info_gen(bdir, side_sha)
    plan_div = resolve_affected_binaries(str(tmp_path), str(bdir), [bin_rel])
    assert plan_div.run_all is True and "ancestor" in plan_div.reason
    assert sha2 != sha1


def test_swarm2_num_re_exponent_sign_tokenization() -> None:
    toks_dec_exp = _tokenize_cpp23("1e-5")
    toks_dec_sub = _tokenize_cpp23("1e - 5")
    assert toks_dec_exp is not None and toks_dec_sub is not None
    assert [(t.kind, t.text) for t in toks_dec_exp] == [("NUM", "1e-5")]
    assert [(t.kind, t.text) for t in toks_dec_sub] == [
        ("NUM", "1e"),
        ("PUNC", "-"),
        ("NUM", "5"),
    ]
    assert is_comment_or_ws_only_cpp_diff("double x = 1e-5;\n", "double x = 1e - 5;\n") is False
    assert is_comment_or_ws_only_cpp_diff("double x = 1E+5;\n", "double x = 1E + 5;\n") is False

    toks_hex_exp = _tokenize_cpp23("0x1p-3")
    toks_hex_sub = _tokenize_cpp23("0x1p - 3")
    assert toks_hex_exp is not None and toks_hex_sub is not None
    assert [(t.kind, t.text) for t in toks_hex_exp] == [("NUM", "0x1p-3")]
    assert [(t.kind, t.text) for t in toks_hex_sub] == [
        ("NUM", "0x1p"),
        ("PUNC", "-"),
        ("NUM", "3"),
    ]
    assert is_comment_or_ws_only_cpp_diff("double x = 0x1p-3;\n", "double x = 0x1p - 3;\n") is False
    assert is_comment_or_ws_only_cpp_diff("double x = 0x1P+3;\n", "double x = 0x1P + 3;\n") is False


def test_p2_13_directive_digit_sep_raw_string_line_splice_and_partial_macro_narrowing(
    monkeypatch, tmp_path: Path
) -> None:
    # 1. Digit separator inside directive must not start a char literal and swallow `/* ... */`.
    src_sep = "#define X 1'000 /* multi\nline comment */\nint y = 1;\n"
    res_sep = _scan_directive(src_sep, 0, 1)
    assert res_sep is not None
    end_i, end_line = res_sep
    assert end_line == 2
    assert src_sep[end_i:] == "\nint y = 1;\n"
    assert is_comment_or_ws_only_cpp_diff(src_sep, src_sep + "  // trailing\n") is True
    assert is_comment_or_ws_only_cpp_diff(src_sep, src_sep.replace("1'000", "2'000")) is False

    # 2. Multiline raw string inside directive stays inside the single DIR token.
    src_raw = '#define MSG R"(\nline2\n)"\nint z = 0;\n'
    toks_raw = _tokenize_cpp23(src_raw)
    assert toks_raw is not None
    assert toks_raw[0].kind == "DIR" and toks_raw[0].start_line == 1 and toks_raw[0].end_line == 3
    assert [t.text for t in toks_raw[1:]] == ["int", "z", "=", "0", ";"]

    # 3. Line-spliced tokens outside directives/comments/literals must fail safe to None.
    for spliced in (
        "/\\\n* spliced comment */\nint x = 1;\n",
        "%\\\n:define FOO 1\nint x = 1;\n",
        "TE\\\nST(A, B) {}\n",
        "int a\\\nb = 1;\n",
    ):
        assert _tokenize_cpp23(spliced) is None, spliced

    # 4. Partial macro TEST() mix: editing literal CaseAlpha + header-macro-named CaseGamma
    #    must refuse unsafe narrowing so ExpandedSuite.CaseGamma is never silently dropped.
    macro_cu = (
        "#include <gtest/gtest.h>\n"
        '#include "suite_macros.hpp"\n'
        "TEST(DemoSuite, CaseAlpha) {\n"
        "    EXPECT_EQ(1, 1);\n"
        "}\n"
        "TEST(HEADER_MACRO_SUITE, CaseGamma) {\n"
        "    EXPECT_EQ(2, 2);\n"
        "}\n"
    )
    rel = "hydra3_cpp/tests/gtest_macro_mix.cu"
    _init_git_repo(tmp_path, {rel: macro_cu})
    (tmp_path / rel).write_text(
        macro_cu.replace(
            "EXPECT_EQ(1, 1);", "EXPECT_EQ(1, 1); /* a */ int a = 1; (void)a;"
        ).replace("EXPECT_EQ(2, 2);", "EXPECT_EQ(2, 2); int g = 2; (void)g;"),
        encoding="utf-8",
    )
    bdir = tmp_path / "build" / "hydra3"
    bin_rel = "hydra3_cpp/hydra3_gtest_macro_mix"
    (bdir / "hydra3_cpp").mkdir(parents=True, exist_ok=True)
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    (bdir / bin_rel).write_text("elf", encoding="utf-8")
    deps_txt = f"obj/gtest_macro_mix.cu.o: #deps 1, deps mtime 1 (VALID)\n    {tmp_path / rel}\n\n"
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="obj/gtest_macro_mix.cu.o"]\n'
        f'"0x2" [label="{bin_rel}"]\n'
        '"0x1" -> "0x2"\n'
        "}\n"
    )
    ctest_payload = (
        '{"tests": ['
        f'{{"name": "mix.DemoSuite.CaseAlpha", "command": ["{bdir / bin_rel}", "--gtest_filter=DemoSuite.CaseAlpha"]}},'
        f'{{"name": "mix.ExpandedSuite.CaseGamma", "command": ["{bdir / bin_rel}", "--gtest_filter=ExpandedSuite.CaseGamma"]}}'
        "]}"
    )
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=ctest_payload, stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", fake_run)
    plan = resolve_affected_ctests(str(tmp_path), str(bdir))
    assert not plan.run_all
    assert plan.affected_gtest_filters == {}
    assert set(plan.affected_ctests) == {
        "mix.DemoSuite.CaseAlpha",
        "mix.ExpandedSuite.CaseGamma",
    }


def test_p2_06_gpu_sched_global_trigger_and_check_all_guards(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "_affected_tests.detect_changed_files",
        lambda _r, _b: (["scripts/_gpu_sched.py"], "working-tree", None),
    )
    plan = resolve_affected_binaries(str(tmp_path), str(tmp_path / "b"), ["bin_a", "bin_b"])
    assert plan.run_all is True
    assert plan.affected_bins == frozenset({"bin_a", "bin_b"})

    # _resolve_non_ctest_scope checks _global_trigger_reason even when build.ninja is absent.
    monkeypatch.setattr(
        "run_check_all.detect_changed_files",
        lambda _r, _b: (["scripts/_gpu_sched.py"], "working-tree", None),
    )
    run_scripts, tpu_py, tpu_host = _resolve_non_ctest_scope(
        str(tmp_path), str(tmp_path / "no_such_build"), "auto"
    )
    assert run_scripts is True
    assert tpu_py == TPU_CPU_CORE_TESTS
    assert tpu_host == TPU_HOST_TEST_BINS

    # P2-07: JAX_COMPILATION_CACHE_MAX_SIZE defaults to 4 GiB so LRUCache keeps filelock enabled.
    monkeypatch.delenv("JAX_COMPILATION_CACHE_MAX_SIZE", raising=False)
    tpu_env = _tpu_cpu_env(str(tmp_path))
    assert tpu_env["JAX_COMPILATION_CACHE_MAX_SIZE"] == "4294967296"

    # P1-HAR-05: auto-detected sibling san-memcheck requires matching arch + build type.
    b_std = tmp_path / "build" / "hydra3"
    b_mc = tmp_path / "build" / "hydra3-san-memcheck"
    b_h100 = tmp_path / "build" / "hydra3-h100"
    for d, arch, btype, extra in (
        (b_std, "120a", "Release", "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=OFF\n"),
        (b_mc, "120a", "Release", "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=ON\n"),
        (b_h100, "90a", "Release", "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=OFF\n"),
    ):
        d.mkdir(parents=True, exist_ok=True)
        (d / "build.ninja").write_text("# mock\n", encoding="utf-8")
        (d / "CMakeCache.txt").write_text(
            f"CMAKE_BUILD_TYPE:STRING={btype}\n"
            "CMAKE_CUDA_ARCHITECTURES:STRING=75\n"
            f"HYDRA3_CUDA_ARCHS:STRING={arch}\n"
            "HYDRA3_HOST_ASAN:BOOL=OFF\n"
            f"{extra}",
            encoding="utf-8",
        )
    assert _memcheck_cache_matches(str(b_std), str(b_mc)) is True
    assert _memcheck_cache_matches(str(b_h100), str(b_mc)) is False
    monkeypatch.delenv("HYDRA3_MEMCHECK_BUILD_DIR", raising=False)
    assert _resolve_memcheck_build_dir(str(b_std)) == (str(b_mc), False)
    assert _resolve_memcheck_build_dir(str(b_h100)) == (None, False)

    # P2-14: _tpu_cmake_has_target catches FileNotFoundError cleanly when ninja is absent.
    def _raise_fnf(*_a, **_kw):
        raise FileNotFoundError("ninja")

    monkeypatch.setattr("run_check_all.subprocess.run", _raise_fnf)
    assert _tpu_cmake_has_target(str(b_std), "_mahcu_tpu_ext") is False

    # P1-HAR-08: HYDRA3_TPU_BUILD_PYTHON=OFF or stale _mahcu_tpu_ext fails closed under require_tpu_host.
    tpu_bdir = tmp_path / "build" / "hydra3-tpu"
    tpu_bdir.mkdir(parents=True, exist_ok=True)
    (tpu_bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    (tpu_bdir / "CMakeCache.txt").write_text("HYDRA3_TPU_BUILD_PYTHON:BOOL=OFF\n", encoding="utf-8")
    monkeypatch.delenv("HYDRA3_TPU_BUILD_DIR", raising=False)
    rc_off, _, _ = _prebuild_tpu(
        str(tmp_path),
        2,
        host_bins=("test_mahcu_tpu_host",),
        need_ext=True,
        require_tpu_host=True,
    )
    assert rc_off == 2

    (tpu_bdir / "CMakeCache.txt").write_text("HYDRA3_TPU_BUILD_PYTHON:BOOL=ON\n", encoding="utf-8")
    ext_so = tpu_bdir / "_mahcu_tpu_ext.cpython-312-x86_64-linux-gnu.so"
    ext_so.write_bytes(b"elf")
    src_cpp = tmp_path / "hydra3_tpu" / "cpp" / "mahcu_tpu_nb.cpp"
    src_cpp.parent.mkdir(parents=True, exist_ok=True)
    src_cpp.write_text("// newer\n", encoding="utf-8")
    old_ns = os.stat(src_cpp).st_mtime_ns - 5_000_000_000
    os.utime(ext_so, ns=(old_ns, old_ns))
    rc_stale, _, out_stale = _run_tpu_python_tests(
        str(tmp_path),
        (),
        require_tpu=False,
        require_tpu_host=True,
        built_tpu_bdir=str(tpu_bdir),
    )
    assert rc_stale == 2 and "older than" in out_stale
