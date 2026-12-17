"""Unit and integration tests for exact Ninja + Git diff affected-test resolution."""

from __future__ import annotations

import ctypes as ct
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import contextmanager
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
    compute_effective_affected_ref,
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


def _write_build_info_gen(bdir: Path, sha: str, *, dirty: bool = False, diff_sha: str = "") -> None:
    gen = bdir / "generated" / "build_info_gen.cpp"
    gen.parent.mkdir(parents=True, exist_ok=True)
    gen.write_text(
        "namespace hydra3::detail {\n"
        "namespace {\n"
        f'const char kGitShaBuf[64] = "{sha}";\n'
        f'const char kGitDiffSha256Buf[80] = "{diff_sha}";\n'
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
    _write_build_info_gen(bdir, sha1[:10], dirty=False)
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

    with monkeypatch.context() as mp:
        mp.setattr("run_check_all.subprocess.run", _raise_fnf)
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


def _setup_p1_03_mock_repo(tmp_path: Path) -> tuple[Path, Path, str, str, str, str, str, str]:
    """Create a mini Git repo + mock Ninja/CTest build dir for P1-03 `--build --affected` tests."""
    test_rel = "hydra3_cpp/tests/gtest_demo.cu"
    _init_git_repo(
        tmp_path,
        {".gitignore": "build/\nmahcu/assets/\n", test_rel: _SAMPLE_GTEST_CU, "README.md": "v1\n"},
    )
    sha1 = _git(tmp_path, "rev-parse", "HEAD").strip()

    # Commit 2 modifies CaseBeta.
    (tmp_path / test_rel).write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_EQ(y, 6);", "EXPECT_EQ(y, 99);"),
        encoding="utf-8",
    )
    _git(tmp_path, "add", test_rel)
    _git(tmp_path, "commit", "-q", "-m", "break CaseBeta")
    sha2 = _git(tmp_path, "rev-parse", "HEAD").strip()

    bdir = tmp_path / "build" / "hydra3"
    bin_rel = "hydra3_cpp/hydra3_gtest_demo"
    (bdir / "hydra3_cpp").mkdir(parents=True, exist_ok=True)
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    (bdir / "ctest_resources.json").write_text("{}", encoding="utf-8")
    bin_path = bdir / bin_rel
    bin_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_path.chmod(0o755)
    deps_txt = f"obj/gtest_demo.cu.o: #deps 1, deps mtime 1 (VALID)\n    {tmp_path / test_rel}\n\n"
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="obj/gtest_demo.cu.o"]\n'
        f'"0x2" [label="{bin_rel}"]\n'
        '"0x1" -> "0x2"\n'
        "}\n"
    )
    ctest_payload = (
        '{"tests": ['
        f'{{"name": "demo.DemoSuite.CaseAlpha", "command": ["{bin_path}", "--gtest_filter=DemoSuite.CaseAlpha"]}},'
        f'{{"name": "demo.DemoSuite.CaseBeta", "command": ["{bin_path}", "--gtest_filter=DemoSuite.CaseBeta"]}}'
        "]}"
    )
    return (
        tmp_path,
        bdir,
        sha1,
        sha2,
        test_rel,
        bin_rel,
        deps_txt,
        graph_txt + "|||" + ctest_payload,
    )


def test_p1_03_build_affected_survives_build_info_gen_overwrite_all_4_scenarios(
    monkeypatch, tmp_path: Path
) -> None:
    import run_check_all
    import run_gpu_sanitizers
    import run_test_fast

    repo, bdir, sha1, sha2, test_rel, bin_rel, deps_txt, packed = _setup_p1_03_mock_repo(tmp_path)
    graph_txt, ctest_payload = packed.split("|||", 1)
    assets_dir = repo / "mahcu" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    real_run = subprocess.run

    def fake_affected_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=ctest_payload, stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", fake_affected_run)
    monkeypatch.setattr(run_test_fast, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_test_fast, "find_repo_root", lambda _p: str(repo))

    @contextmanager
    def _noop_mps():
        yield

    monkeypatch.setattr(run_test_fast, "mps_session", _noop_mps)

    def _run_test_fast_case() -> list[str]:
        ctest_cmds: list[list[str]] = []

        def fake_build(build_dir: str, targets: list[str] | None, _jobs: int) -> int:
            # Simulate Ninja running gen_build_info.py and overwriting build_info_gen.cpp to HEAD!
            cur_head = _git(repo, "rev-parse", "HEAD").strip()
            _write_build_info_gen(Path(build_dir), cur_head, dirty=False)
            return 0

        def fake_ctest(cmd: list[str], *, cwd: str) -> int:
            _ = cwd
            ctest_cmds.append(list(cmd))
            return 0

        with monkeypatch.context() as mp:
            mp.setattr(run_test_fast, "_build_targets", fake_build)
            mp.setattr(run_test_fast, "_run_ctest_in_group", fake_ctest)
            mp.setattr(
                sys,
                "argv",
                [
                    "run_test_fast.py",
                    str(bdir),
                    str(bdir / "ctest_resources.json"),
                    "--build",
                    "--affected",
                ],
            )
            rc = run_test_fast.main()
        assert rc == 0
        assert len(ctest_cmds) == 1
        return ctest_cmds[0]

    def _run_sanitizers_case() -> tuple[set[str], dict[str, tuple[str, ...]]]:
        captured_filters: dict[str, tuple[str, ...]] = {}
        captured_bins: set[str] = set()

        def fake_ninja_build(build_dir: str, rel_bins: list[str], _jobs: int) -> int:
            _ = rel_bins
            cur_head = _git(repo, "rev-parse", "HEAD").strip()
            _write_build_info_gen(Path(build_dir), cur_head, dirty=False)
            return 0

        fake_bin = str(bdir / bin_rel)
        fake_job = run_gpu_sanitizers.BaseJob(
            "memcheck", "hydra3_gtest_demo", fake_bin, ("--gtest_brief=1",), ()
        )

        def fake_expand(base_jobs, *_a, affected_gtest_filters=None, **_kw):
            for j in base_jobs:
                captured_bins.add(os.path.relpath(j.exe, str(bdir)))
            if affected_gtest_filters:
                captured_filters.update(affected_gtest_filters)
            return [], 0, 0

        with monkeypatch.context() as mp:
            mp.setattr(run_gpu_sanitizers, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
            mp.setattr(run_gpu_sanitizers, "find_repo_root", lambda _p: str(repo))
            mp.setattr(run_gpu_sanitizers, "_build_ninja_bins", fake_ninja_build)
            mp.setattr(run_gpu_sanitizers, "build_jobs", lambda *_a, **_kw: [fake_job])
            mp.setattr(run_gpu_sanitizers, "discover_all_cases", lambda _j: {})
            mp.setattr(run_gpu_sanitizers, "_gpu_vram_mb", lambda: (8192, 8192))
            mp.setattr(run_gpu_sanitizers, "expand_shards", fake_expand)
            mp.setattr(run_gpu_sanitizers, "_run_phase", lambda *_a, **_kw: None)
            mp.setattr(
                run_gpu_sanitizers,
                "_probe_san_caps",
                lambda _s: run_gpu_sanitizers.SanCaps(True, True, True, True, False, (2026, 4)),
            )
            mp.setattr(
                run_gpu_sanitizers,
                "_san_env_sig",
                lambda *_a, **_kw: "sig",
            )
            mp.setenv("HYDRA3_SANITIZER_BIN", "/bin/true")
            mp.setenv("HYDRA3_MEMCHECK_BUILD_DIR", "off")
            mp.setattr(
                sys,
                "argv",
                ["run_gpu_sanitizers.py", str(bdir), str(assets_dir), "--build", "--affected"],
            )
            rc = run_gpu_sanitizers.main()
        assert rc == 0
        return captured_bins, captured_filters

    # Scenario 1: Dirty README.md over unbuilt C1..C2 (CaseBeta) -> MUST NOT drop CaseBeta.
    _write_build_info_gen(bdir, sha1)
    (repo / "README.md").write_text("v1 dirty\n", encoding="utf-8")
    eff_ref, force_full, _ = compute_effective_affected_ref(str(repo), str(bdir), None)
    assert eff_ref == sha1 and force_full is False
    cmd1 = _run_test_fast_case()
    assert "-R" in cmd1 and "CaseBeta" in cmd1[cmd1.index("-R") + 1]

    _write_build_info_gen(bdir, sha1)
    san_bins1, san_flt1 = _run_sanitizers_case()
    assert san_bins1 == {bin_rel}
    assert san_flt1 == {bin_rel: ("DemoSuite.CaseBeta",)}

    # Scenario 2: Dirty CaseAlpha over unbuilt broken CaseBeta -> MUST include BOTH.
    _write_build_info_gen(bdir, sha1)
    (repo / test_rel).write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_EQ(y, 6);", "EXPECT_EQ(y, 99);").replace(
            "EXPECT_EQ(fn(2), 4);", "EXPECT_EQ(fn(2), 4);\n    EXPECT_GT(x, 0);"
        ),
        encoding="utf-8",
    )
    cmd2 = _run_test_fast_case()
    rx2 = cmd2[cmd2.index("-R") + 1] if "-R" in cmd2 else ""
    assert "-R" not in cmd2 or ("CaseAlpha" in rx2 and "CaseBeta" in rx2)

    _write_build_info_gen(bdir, sha1)
    san_bins2, san_flt2 = _run_sanitizers_case()
    assert san_bins2 == {bin_rel}
    assert san_flt2 == {bin_rel: ("DemoSuite.CaseAlpha", "DemoSuite.CaseBeta")}

    # Scenario 3: Clean worktree with 2+ unbuilt commits (C2=CaseBeta, C3=README) -> MUST catch C2.
    _git(repo, "checkout", "--", test_rel)
    (repo / "README.md").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "docs only C3")
    _write_build_info_gen(bdir, sha1)
    eff_clean, force_clean, _ = compute_effective_affected_ref(str(repo), str(bdir), None)
    assert eff_clean == f"{sha1}..HEAD" and force_clean is False
    cmd3 = _run_test_fast_case()
    assert "-R" in cmd3 and "CaseBeta" in cmd3[cmd3.index("-R") + 1]

    _write_build_info_gen(bdir, sha1)
    san_bins3, san_flt3 = _run_sanitizers_case()
    assert san_bins3 == {bin_rel}
    assert san_flt3 == {bin_rel: ("DemoSuite.CaseBeta",)}

    # Scenario 4: check-all --affected with CMakeLists.txt in C1..HEAD + dirty README.md ->
    # Phase 0 overwrites build_info_gen.cpp to HEAD, yet fast_cmd & san_cmd MUST omit --affected!
    (repo / "CMakeLists.txt").write_text("# cmake\n", encoding="utf-8")
    _git(repo, "add", "CMakeLists.txt")
    _git(repo, "commit", "-q", "-m", "touch cmake C4")
    sha4 = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "README.md").write_text("v2 dirty\n", encoding="utf-8")
    _write_build_info_gen(bdir, sha2)

    forwarded_cmds: list[list[str]] = []

    def fake_check_all_run(cmd, *args, **kwargs):
        if cmd[:2] == ["cmake", "--build"] and "--target" not in cmd:
            _write_build_info_gen(bdir, sha4, dirty=True)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) >= 2 and str(cmd[1]).endswith("run_gpu_sanitizers.py"):
            forwarded_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    def fake_run_captured(cmd, *args, **kwargs):
        _ = args, kwargs
        forwarded_cmds.append(list(cmd))
        return 0, 0.01, ""

    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_check_all, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_check_all, "_resolve_memcheck_build_dir", lambda _b: (None, False))
        mp.setattr(run_check_all, "_prewarm_ctest_discovery", lambda _b: None)
        mp.setattr(run_check_all, "_prebuild_tpu", lambda *_a, **_kw: (0, None, frozenset()))
        mp.setattr(run_check_all, "_run_script_tests", lambda _r: (0, 0.01, ""))
        mp.setattr(run_check_all, "_run_tpu_python_tests", lambda *_a, **_kw: (0, 0.01, ""))
        mp.setattr(run_check_all, "_run_tpu_host_tests", lambda *_a, **_kw: (0, 0.01, ""))
        mp.setattr(run_check_all, "run_captured", fake_run_captured)
        mp.setattr(run_check_all.subprocess, "run", fake_check_all_run)
        mp.setattr(
            sys,
            "argv",
            ["run_check_all.py", str(bdir), str(assets_dir), "--build", "--affected"],
        )
        rc_ca = run_check_all.main()
    assert rc_ca == 0
    fast_calls = [
        c for c in forwarded_cmds if len(c) >= 2 and str(c[1]).endswith("run_test_fast.py")
    ]
    san_calls = [
        c for c in forwarded_cmds if len(c) >= 2 and str(c[1]).endswith("run_gpu_sanitizers.py")
    ]
    assert len(fast_calls) == 1 and "--affected" not in fast_calls[0]
    assert len(san_calls) == 1 and "--affected" not in san_calls[0]


def test_p2_16_dirty_build_clean_revert_vs_dirty_loop_and_lexer_and_ext_triggers(
    monkeypatch, tmp_path: Path
) -> None:
    repo, bdir, _sha1, sha2, test_rel, bin_rel, deps_txt, packed = _setup_p1_03_mock_repo(tmp_path)
    graph_txt, _ = packed.split("|||", 1)
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", fake_run)

    # 1. kGitDirty=true while worktree is now clean (reverted dirty build) -> force_full=True.
    _write_build_info_gen(bdir, sha2, dirty=True, diff_sha="0" * 64)
    _, force_full, reason = compute_effective_affected_ref(str(repo), str(bdir), None)
    assert force_full is True and "kGitDirty=true" in reason
    plan_rev = resolve_affected_binaries(str(repo), str(bdir), [bin_rel])
    assert plan_rev.run_all is True and "kGitDirty=true" in plan_rev.reason

    # 2. Normal dirty iterative loop: kGitDirty=true while tracked worktree is dirty stays fast.
    (repo / test_rel).write_text(
        (repo / test_rel)
        .read_text(encoding="utf-8")
        .replace("EXPECT_EQ(fn(2), 4);", "EXPECT_EQ(fn(2), 4);\n    EXPECT_GT(x, 0);"),
        encoding="utf-8",
    )
    _, force_dirty, _ = compute_effective_affected_ref(str(repo), str(bdir), None)
    assert force_dirty is False
    plan_dirty = resolve_affected_binaries(str(repo), str(bdir), [bin_rel])
    assert not plan_dirty.run_all
    assert plan_dirty.affected_gtest_filters == {bin_rel: ("DemoSuite.CaseAlpha",)}

    # 3. kGitDirty=true + mismatched diff hash + comment-only edit -> MUST NOT skip as comment-only!
    _git(repo, "checkout", "--", test_rel)
    (repo / test_rel).write_text(
        "// reverted semantic edit down to comment\n"
        + (repo / test_rel).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    plan_cmt_mismatch = resolve_affected_binaries(str(repo), str(bdir), [bin_rel])
    assert not plan_cmt_mismatch.run_all
    assert plan_cmt_mismatch.dirty_diff_mismatch is True
    assert plan_cmt_mismatch.affected_bins == frozenset({bin_rel})

    # Matching diff hash re-enables comment-only skip cleanly.
    cur_diff_bytes = subprocess.run(
        ["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, check=True
    ).stdout
    _write_build_info_gen(
        bdir, sha2, dirty=True, diff_sha=hashlib.sha256(cur_diff_bytes).hexdigest()
    )
    plan_cmt_match = resolve_affected_binaries(str(repo), str(bdir), [bin_rel])
    assert not plan_cmt_match.run_all
    assert plan_cmt_match.dirty_diff_mismatch is False
    assert plan_cmt_match.affected_bins == frozenset()

    # 4. P2-16(a): newly added test_ext_tpu_parity.py triggers.
    all_core_ext = set(TPU_CPU_CORE_TESTS) | set(TPU_CPU_EXT_TESTS)
    for shared_rel in (
        "hydra3_tpu/hydra3_tpu/eval_tpu.py",
        "hydra3_tpu/hydra3_tpu/kernels/__init__.py",
        "hydra3_tpu/hydra3_tpu/kernels/dispatch.py",
    ):
        _, tpu_tests, _ = resolve_affected_non_ctest([shared_rel])
        assert set(tpu_tests) == all_core_ext, shared_rel
    script_hit, tpu_tests, _ = resolve_affected_non_ctest(["scripts/v72_clearml_eval_log.py"])
    assert script_hit is True and tpu_tests == TPU_CPU_EXT_TESTS

    # 5. P2-16(c): multiline block comment before #define + escaped backslash + line splice.
    toks_bc = _tokenize_cpp23("/* multi\nline */ #define FOO 1\nint x = 0;\n")
    assert toks_bc is not None and toks_bc[0].kind == "DIR"
    assert _tokenize_cpp23("int a = 1; /* multi\nline */ #define FOO 1\n") is None
    src_esc_splice = '#define S "foo\\\\\n" + 1\nint y = 2;\n'
    res_es = _scan_directive(src_esc_splice, 0, 1)
    assert res_es is not None and res_es[1] == 2
    assert src_esc_splice[res_es[0] :] == "\nint y = 2;\n"


def test_p1_04_test_tpu_host_bash_set_e_aborts_on_cmake_failure() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    task_cmd = str(cfg["tool"]["pixi"]["tasks"]["test-tpu-host"])
    assert "bash -lc 'set -e;" in task_cmd
    # Ensure cmake -S is separated by `;` (not `&&`), so `set -e` aborts immediately on failure.
    assert "-DHYDRA3_TPU_BUILD_PYTHON=ON; extra=();" in task_cmd
    p = subprocess.run(
        ["bash", "-lc", "set -e; false; extra=(); echo SHOULD_NOT_RUN"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode != 0 and "SHOULD_NOT_RUN" not in p.stdout


def test_p2_02_and_p2_19_run_test_fast_double_signal_and_rc0_orphan_cleanup(
    monkeypatch,
) -> None:
    import run_test_fast

    # Spawn a SIGTERM-ignoring process in its own session/pgid.
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
        ],
        start_new_session=True,
    )
    time.sleep(0.05)

    def _interrupt_mps(_pgid: int) -> list[int]:
        raise KeyboardInterrupt("simulated 2nd SIGINT during MPS terminate")

    monkeypatch.setattr(run_test_fast, "mps_terminate_client_tree", _interrupt_mps)
    raised = False
    try:
        run_test_fast._terminate_proc_group(proc, use_mps=True, grace_s=0.05)
    except KeyboardInterrupt:
        raised = True
    assert raised is True
    assert proc.poll() is not None
    assert run_test_fast._pgid_has_live_procs(proc.pid) is False

    # P2-19: even when parent exits rc=0, surviving background grandchild in private pgid is reaped.
    child_code = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "sys.exit(0)"
    )
    called_cleanup: list[int] = []
    real_term = run_test_fast._terminate_proc_group

    def _spy_term(p, *, use_mps: bool, grace_s: float = 1.5) -> None:
        called_cleanup.append(p.pid)
        real_term(p, use_mps=use_mps, grace_s=grace_s)

    monkeypatch.setattr(run_test_fast, "_terminate_proc_group", _spy_term)
    rc = run_test_fast._run_ctest_in_group([sys.executable, "-c", child_code], cwd=str(ROOT))
    assert rc == 0
    assert len(called_cleanup) == 1
    assert run_test_fast._pgid_has_live_procs(called_cleanup[0]) is False


def test_p2_03_and_p2_19_mps_cvd_spec_and_nvml_sched(monkeypatch, tmp_path: Path) -> None:
    import _gpu_sched
    import _mps

    two_gpus = ({0: "GPU-aaaa-1111", 1: "GPU-bbbb-2222"}, ["GPU-aaaa-1111", "GPU-bbbb-2222"])
    one_gpu = ({0: "GPU-aaaa-1111"}, ["GPU-aaaa-1111"])

    with monkeypatch.context() as mp:
        mp.setattr(_mps, "_enumerate_gpu_uuids", lambda: two_gpus)
        # Stop at first invalid/empty/out-of-range token: never expose trailing GPUs.
        assert _mps._resolve_cvd_uuids("0,99,1") == ["GPU-aaaa-1111"]
        assert _mps._resolve_cvd_uuids("0,invalid,1") == ["GPU-aaaa-1111"]
        assert _mps._resolve_cvd_uuids("0,,1") == ["GPU-aaaa-1111"]
        assert _mps._resolve_cvd_uuids(",1") == []
        assert _mps._resolve_cvd_uuids("GPU-") == []
        assert _mps._resolve_cvd_uuids("GPU-aaaa") == ["GPU-aaaa-1111"]
        for hide_val in ("", "-1", "None", "void", "99", ",1", "GPU-"):
            assert _mps._cvd_hides_all_gpus(hide_val) is True, hide_val
            assert _mps._resolve_target_gpus({"CUDA_VISIBLE_DEVICES": hide_val}) == ("", "", [], "")
        # Hide-all in mps_session skips MPS AND preserves CUDA_VISIBLE_DEVICES.
        mp.setattr(_mps.shutil, "which", lambda _n: "/usr/bin/nvidia-cuda-mps-control")
        mp.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setenv("CUDA_VISIBLE_DEVICES", "None")
        with _mps.mps_session():
            assert os.environ.get("CUDA_VISIBLE_DEVICES") == "None"
            assert not os.environ.get("CUDA_MPS_PIPE_DIRECTORY")

    with monkeypatch.context() as mp:
        mp.setattr(_mps, "_enumerate_gpu_uuids", lambda: one_gpu)
        assert _mps._resolve_cvd_uuids("1,0") == []
        assert _mps._cvd_hides_all_gpus("1,0") is True

    # P2-19: strip_mps_env uses setdefault so explicit override isn't clobbered.
    env_ov = {
        "CUDA_VISIBLE_DEVICES": "2",
        _mps._ORIG_CVD_K: "1",
        _mps._PIPE_K: "/tmp/p",
    }
    _mps.strip_mps_env(env_ov)
    assert env_ov["CUDA_VISIBLE_DEVICES"] == "2" and env_ov[_mps._PIPE_K] == ""
    env_restore = {_mps._ORIG_CVD_K: "1", _mps._PIPE_K: "/tmp/p"}
    _mps.strip_mps_env(env_restore)
    assert env_restore["CUDA_VISIBLE_DEVICES"] == "1"

    # P2-19: active_gpu_selector prefers _TARGET_DEVICES_K over _ORIG_CVD_K and halts on `,1`.
    assert (
        _mps.active_gpu_selector({_mps._TARGET_DEVICES_K: "GPU-aaaa-1111", _mps._ORIG_CVD_K: "1"})
        == "GPU-aaaa-1111"
    )
    assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": ",1"}) == 0

    # P2-19: pre-r595 absent state.json + pre-exported PROTO=3 must NOT invoke `-p 3`.
    with monkeypatch.context() as mp:
        mp.setenv(_mps._PROTO_K, "3")
        mp.setattr(_mps.shutil, "which", lambda _n: "/fake/mps-ctrl")
        mp.setattr(_mps, "_binary_supports_mps_v3", lambda _c: False)
        pipe_d = tmp_path / "no_state_pipe"
        pipe_d.mkdir()
        _, proto = _mps._resolve_ctrl_pipe_and_proto(str(pipe_d))
        assert proto == 2
        seen_cmds: list[list[str]] = []
        mp.setattr(_mps, "_run_out", lambda cmd, **_kw: seen_cmds.append(list(cmd)) or (0, ""))
        _mps._list_active_mps_clients("/fake/mps-ctrl", str(pipe_d), 3)
        assert seen_cmds and all("-p" not in c for c in seen_cmds)

    # P2-19: HYDRA3_MPS_PROTOCOL=2 rejects reusing warm v3 daemon.
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_MPS_PROTOCOL", "2")
        assert _mps._proto_matches_requested(3) is False
        assert _mps._proto_matches_requested(2) is True

    # P2-19: _spawn_idle_reaper passes -E PATH=... to systemd-run.
    with monkeypatch.context() as mp:
        reaper_cmds: list[list[str]] = []
        mp.setattr(_mps, "_systemd_user_available", lambda: "/usr/bin/systemd-run")
        mp.setattr(_mps.shutil, "which", lambda _n: None)
        mp.setattr(_mps, "_run_q", lambda cmd, **_kw: reaper_cmds.append(list(cmd)) or 0)
        _mps._spawn_idle_reaper(str(tmp_path / "mps"), 60.0)
        assert reaper_cmds and any(arg.startswith("PATH=") for arg in reaper_cmds[0])

    # P2-19: _gpu_sched comma-split, halt on invalid first token, default device_index=None, MIG+ambiguity.
    with monkeypatch.context() as mp:
        mp.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        assert _gpu_sched._resolve_gpu_selector() == 1
        assert _gpu_sched.NvmlMonitor()._idx == 1
        mp.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        mp.delenv("HYDRA3_MPS_TARGET_DEVICES", raising=False)
        mp.delenv("HYDRA3_MPS_ORIG_CUDA_VISIBLE_DEVICES", raising=False)
        assert _gpu_sched.NvmlMonitor()._idx == 0
    assert _gpu_sched._resolve_gpu_selector("1,2") == 1
    assert _gpu_sched._resolve_gpu_selector(",1") == 0
    assert _gpu_sched._resolve_gpu_selector("invalid,1") == 0
    assert _gpu_sched._resolve_gpu_selector("GPU-") == 0

    class _CFn:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    class _FakeNvml:
        def __init__(self, gpu_uuids: list[str], mig_map: dict[int, list[str]]) -> None:
            self._gpu_uuids = gpu_uuids
            self._mig_map = mig_map
            self.nvmlDeviceGetCount_v2 = _CFn(self._get_count)
            self.nvmlDeviceGetHandleByIndex_v2 = _CFn(self._get_handle)
            self.nvmlDeviceGetUUID = _CFn(self._get_uuid)
            self.nvmlDeviceGetMaxMigDeviceCount = _CFn(self._get_mig_cnt)
            self.nvmlDeviceGetMigDeviceHandleByIndex = _CFn(self._get_mig_handle)

        def _get_count(self, ptr) -> int:
            ptr._obj.value = len(self._gpu_uuids)
            return 0

        def _get_handle(self, idx: int, ptr) -> int:
            ptr._obj.value = 100 + idx
            return 0

        def _get_mig_cnt(self, dev, ptr) -> int:
            ptr._obj.value = len(self._mig_map.get(int(dev.value) - 100, []))
            return 0

        def _get_mig_handle(self, dev, mi: int, ptr) -> int:
            gidx = int(dev.value) - 100
            ptr._obj.value = 1000 + gidx * 10 + mi
            return 0

        def _get_uuid(self, dev, buf, _sz: int) -> int:
            v = int(dev.value)
            if v >= 1000:
                gidx = (v - 1000) // 10
                mi = (v - 1000) % 10
                u = self._mig_map[gidx][mi]
            else:
                u = self._gpu_uuids[v - 100]
            buf.value = u.encode("utf-8")
            return 0

    fake_lib = _FakeNvml(
        ["GPU-aaaa-1111", "GPU-aaaa-2222"],
        {0: ["MIG-xxxx-0001", "MIG-yyyy-0002"], 1: []},
    )
    mon = _gpu_sched.NvmlMonitor("MIG-xxxx")
    out_dev = ct.c_void_p()
    assert mon._lookup_uuid_prefix(fake_lib, "MIG-xxxx", out_dev) == 0
    assert mon._idx == "MIG-xxxx-0001" and out_dev.value == 1000
    assert mon._lookup_uuid_prefix(fake_lib, "GPU-aaaa", out_dev) == -1
    assert mon._lookup_uuid_prefix(fake_lib, "GPU-", out_dev) == -1


def test_p2_05_p2_16b_p2_18_and_swarm2_p1_04_gpu_sanitizers(monkeypatch, tmp_path: Path) -> None:
    import run_gpu_sanitizers as rgs

    # P2-18(b): HYDRA3_RACECHECK_MPS and HYDRA3_MPS_* excluded from cache env sig.
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_RACECHECK_MPS", "1")
        mp.setenv("HYDRA3_MPS_PROTOCOL", "2")
        mp.setenv("HYDRA3_MPS_TARGET_DEVICES", "GPU-aaaa")
        amb = dict(rgs._ambient_hydra_env())
        assert "HYDRA3_RACECHECK_MPS" not in amb
        assert not any(k.startswith("HYDRA3_MPS_") for k in amb)

    # P2-18(c): _cmake_caches_compatible_for_memcheck fails closed on missing keys & MEMCHECK=OFF.
    b1 = tmp_path / "b1"
    b2 = tmp_path / "b2"
    b1.mkdir()
    b2.mkdir()
    base_cache = (
        "CMAKE_BUILD_TYPE:STRING=Release\n"
        "HYDRA3_CUDA_ARCHS:STRING=120a\n"
        "CMAKE_CUDA_ARCHITECTURES:STRING=75\n"
        "HYDRA3_HOST_ASAN:BOOL=OFF\n"
    )
    (b1 / "CMakeCache.txt").write_text(
        base_cache + "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=OFF\n", encoding="utf-8"
    )
    (b2 / "CMakeCache.txt").write_text(
        base_cache + "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=OFF\n", encoding="utf-8"
    )
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is False
    (b2 / "CMakeCache.txt").write_text(base_cache, encoding="utf-8")
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is False
    (b2 / "CMakeCache.txt").write_text(
        base_cache + "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=ON\n", encoding="utf-8"
    )
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is True
    # Missing HYDRA3_CUDA_ARCHS in both -> fail closed.
    (b1 / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n", encoding="utf-8")
    (b2 / "CMakeCache.txt").write_text(
        "CMAKE_BUILD_TYPE:STRING=Release\nHYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=ON\n",
        encoding="utf-8",
    )
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is False

    # P2-18(a): _ninja_has_pending_work does NOT ignore Re-running CMake when needs_sanitize=False
    # and handles escaped spaces in bdir with cmake.verify_globs.
    standalone_bdir = tmp_path / "mahcu_standalone"
    standalone_bdir.mkdir()
    (standalone_bdir / "build.ninja").write_text("rule R\n  command = true\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(
            rgs.subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd, 0, stdout="[1/1] Re-running CMake...\n", stderr=""
            ),
        )
        assert rgs._ninja_has_pending_work(str(standalone_bdir), ["bin_a"]) is True

    spaced_bdir = tmp_path / "my build dir"
    spaced_bdir.mkdir()
    (spaced_bdir / "build.ninja").write_text(
        "build build.ninja: RERUN_CMAKE /tmp/my$ build$ dir/CMakeFiles/cmake.verify_globs CMakeLists.txt\n",
        encoding="utf-8",
    )
    sanitized_contents: list[str] = []

    def _capture_ninja_manifest(cmd, **_kw):
        f_idx = cmd.index("-f") + 1
        sanitized_contents.append(Path(cmd[f_idx]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ninja: no work to do.\n", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(rgs.subprocess, "run", _capture_ninja_manifest)
        assert rgs._ninja_has_pending_work(str(spaced_bdir), ["bin_a"]) is False
    assert sanitized_contents and "cmake.verify_globs" not in sanitized_contents[0]
    assert "/tmp/my$" not in sanitized_contents[0]

    # P2-16(b): expand_shards refuses partial-macro narrowing unless ALL cases matched.
    exe = str(tmp_path / "hydra3_cpp" / "hydra3_gtest_demo")
    job = rgs.BaseJob("memcheck", "hydra3_gtest_demo", exe, ("--gtest_brief=1",), ())
    caps = rgs.SanCaps(True, True, True, True, False, (2026, 4))
    shards_partial, _, _ = rgs.expand_shards(
        [job],
        {(exe, ""): ["DemoSuite.CaseAlpha", "ExpandedSuite.CaseGamma"]},
        {},
        18.0,
        64,
        True,
        "",
        False,
        str(tmp_path),
        "sig",
        caps,
        affected_gtest_filters={
            "hydra3_cpp/hydra3_gtest_demo": ("DemoSuite.CaseAlpha", "HEADER_MACRO.CaseGamma")
        },
        bdir=str(tmp_path),
    )
    assert len(shards_partial) == 1 and shards_partial[0].args == ("--gtest_brief=1",)

    # P2-05: _run_phase derives live mps_active=False when HYDRA3_NO_MPS=1 or mps_session fails.
    shard = rgs.ShardJob(
        "memcheck", "demo::A", exe, ("--gtest_brief=1",), (), ("k1",), (), 1.0, None, True
    )
    seen_disable_mps: list[bool] = []
    seen_mem_limits: list[int | None] = []

    def fake_run_shard(_slot, sh, *_a, disable_mps=False, mps_mem_limit_mb=None, **_kw):
        seen_disable_mps.append(disable_mps)
        seen_mem_limits.append(mps_mem_limit_mb)
        # Parallel fails with non-0, serial retry passes -> MUST NOT waive when mps_active=False!
        if len(seen_disable_mps) == 1:
            return sh, 1, 0.1, "transient failure", 10, 10
        return sh, 0, 0.1, "ok", 10, 10

    @contextmanager
    def _failed_mps():
        # Yields WITHOUT setting CUDA_MPS_PIPE_DIRECTORY (simulates failed MPS startup).
        yield

    class _DummyNvml:
        last_free_vram_mb = 8192

        def __init__(self, *_a, **_kw) -> None:
            pass

        def start(self) -> None:
            pass

        def poll_once(self) -> tuple[int, int, int]:
            return 12288, 8192, 4096

        def job_usage_mb(self, _pgid: int) -> tuple[int, int]:
            return 0, 0

        def close(self) -> None:
            pass

    failed_out: list[str] = []
    flaky_out: list[str] = []
    with monkeypatch.context() as mp:
        mp.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setattr(rgs, "mps_session", _failed_mps)
        mp.setattr(rgs, "NvmlMonitor", _DummyNvml)
        mp.setattr(rgs, "run_shard", fake_run_shard)
        rgs._run_phase(
            "mem/init/sync",
            [shard],
            1,
            1024,
            1024,
            "/bin/true",
            caps,
            2,
            0,
            8,
            30.0,
            False,
            {},
            str(tmp_path / "timings.json"),
            failed_out,
            flaky_out,
            [],
            use_mps=True,
        )
    assert seen_disable_mps == [True, True]
    assert seen_mem_limits == [None, None]
    assert flaky_out == [] and any("non-mps" in f for f in failed_out)

    # Swarm 2 P1-04(a): SIGTERM during non-MPS phase raises SystemExit(143) and kills active child.
    spawned_pids: list[int] = []

    def _run_sleeper_shard(_slot, sh, *_a, active_procs=None, proc_lock=None, on_spawn=None, **_kw):
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        spawned_pids.append(p.pid)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.add(p)
        if on_spawn is not None:
            on_spawn(p.pid)
        # Deliver SIGTERM to the main thread once the child is registered and running.
        threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM)).start()
        try:
            out, _ = p.communicate(timeout=30)
            return sh, p.returncode, 0.1, out or "", 0, 0
        finally:
            if active_procs is not None and proc_lock is not None:
                with proc_lock:
                    active_procs.discard(p)

    with monkeypatch.context() as mp:
        mp.setattr(rgs, "NvmlMonitor", _DummyNvml)
        mp.setattr(rgs, "run_shard", _run_sleeper_shard)
        exit_code = None
        try:
            rgs._run_phase(
                "racecheck",
                [shard],
                1,
                1024,
                1024,
                "/bin/true",
                caps,
                2,
                0,
                8,
                30.0,
                False,
                {},
                str(tmp_path / "timings2.json"),
                [],
                [],
                [],
                use_mps=False,
            )
        except SystemExit as exc:
            exit_code = exc.code
        assert exit_code == 128 + signal.SIGTERM
        assert len(spawned_pids) == 1
        time.sleep(0.05)
        try:
            os.killpg(spawned_pids[0], 0)
            still_alive = True
        except ProcessLookupError:
            still_alive = False
        assert still_alive is False

    # Swarm 2 P1-04(b): Double-signal resilience in Phase-1 MPS teardown kills & reaps active
    # child BEFORE phase_ctx.__exit__() releases the MPS lease.
    mps_events: list[str] = []
    mps_spawned: list[subprocess.Popen[str]] = []

    @contextmanager
    def _tracking_mps():
        prev_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(tmp_path / "fake_mps_pipe")
        mps_events.append("mps_enter")
        try:
            yield
        finally:
            # Every spawned child MUST already be dead & reaped before MPS lease release!
            assert mps_spawned and all(p.poll() is not None for p in mps_spawned)
            mps_events.append("mps_exit")
            if prev_pipe is None:
                os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            else:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = prev_pipe

    def _run_mps_sleeper(_slot, sh, *_a, active_procs=None, proc_lock=None, on_spawn=None, **_kw):
        p = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        mps_spawned.append(p)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.add(p)
        if on_spawn is not None:
            on_spawn(p.pid)
        sig_timer = threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM))
        sig_timer.start()
        try:
            out, _ = p.communicate(timeout=30)
            return sh, p.returncode, 0.1, out or "", 0, 0
        finally:
            sig_timer.cancel()
            if active_procs is not None and proc_lock is not None:
                with proc_lock:
                    active_procs.discard(p)

    with monkeypatch.context() as mp:
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setattr(rgs, "mps_session", _tracking_mps)
        mp.setattr(rgs, "NvmlMonitor", _DummyNvml)
        mp.setattr(rgs, "run_shard", _run_mps_sleeper)

        def _interrupt_mps_term(pid: int) -> list[int]:
            mps_events.append(f"mps_term:{pid}")
            raise KeyboardInterrupt("simulated 2nd signal during MPS teardown")

        mp.setattr(rgs, "mps_terminate_client_tree", _interrupt_mps_term)
        got_exc: BaseException | None = None
        try:
            rgs._run_phase(
                "mem/init/sync",
                [shard],
                1,
                1024,
                1024,
                "/bin/true",
                caps,
                2,
                0,
                8,
                30.0,
                False,
                {},
                str(tmp_path / "timings3.json"),
                [],
                [],
                [],
                use_mps=True,
            )
        except (KeyboardInterrupt, SystemExit) as exc:
            got_exc = exc
        assert got_exc is not None
        assert mps_events[0] == "mps_enter"
        assert mps_events[-1] == "mps_exit"
        assert any(ev.startswith("mps_term:") for ev in mps_events)
        assert len(mps_spawned) == 1 and mps_spawned[0].poll() is not None


def test_p2_17_and_swarm2_p1_03_check_all_and_lint_all_guards(monkeypatch, tmp_path: Path) -> None:
    import run_check_all
    import run_lint_all

    # P2-17(a): explicit HYDRA3_MEMCHECK_BUILD_DIR with incompatible cache is rejected.
    b_std = tmp_path / "build" / "hydra3"
    b_bad = tmp_path / "build" / "hydra3-h100"
    for d, arch, san in ((b_std, "120a", "OFF"), (b_bad, "90a", "ON")):
        d.mkdir(parents=True, exist_ok=True)
        (d / "build.ninja").write_text("# mock\n", encoding="utf-8")
        (d / "CMakeCache.txt").write_text(
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "CMAKE_CUDA_ARCHITECTURES:STRING=75\n"
            f"HYDRA3_CUDA_ARCHS:STRING={arch}\n"
            "HYDRA3_HOST_ASAN:BOOL=OFF\n"
            f"HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL={san}\n",
            encoding="utf-8",
        )
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_MEMCHECK_BUILD_DIR", str(b_bad))
        assert _resolve_memcheck_build_dir(str(b_std)) == (None, False)

    # P2-17(b): _tpu_cmake_has_target queries ninja BEFORE checking stale CMakeFiles/<t>.dir.
    tpu_bdir = tmp_path / "build" / "hydra3-tpu"
    (tpu_bdir / "CMakeFiles" / "_mahcu_tpu_ext.dir").mkdir(parents=True, exist_ok=True)
    (tpu_bdir / "build.ninja").write_text("# mock without _mahcu_tpu_ext\n", encoding="utf-8")
    assert _tpu_cmake_has_target(str(tpu_bdir), "_mahcu_tpu_ext") is False

    # P2-17(c): _prewarm_ctest_discovery handles absent ctest cleanly in both runners.
    (b_std / "CTestTestfile.cmake").write_text("# empty\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(run_check_all.shutil, "which", lambda _n: None)
        mp.setattr(run_lint_all.shutil, "which", lambda _n: None)
        run_check_all._prewarm_ctest_discovery(str(b_std))
        run_lint_all._prewarm_ctest_discovery(b_std)

    # P2-17(e): _resolve_non_ctest_scope catches ext TPU edit in C1..HEAD despite dirty CMakeLists.txt.
    repo = tmp_path / "ext_repo"
    ext_file = "hydra3_tpu/hydra3_tpu/ext/mortal_net.py"
    _init_git_repo(repo, {ext_file: "v = 1\n", "CMakeLists.txt": "# v1\n"})
    sha1 = _git(repo, "rev-parse", "HEAD").strip()
    (repo / ext_file).write_text("v = 2\n", encoding="utf-8")
    _git(repo, "add", ext_file)
    _git(repo, "commit", "-q", "-m", "edit ext")
    (repo / "CMakeLists.txt").write_text("# dirty\n", encoding="utf-8")
    b_ext = repo / "build" / "hydra3"
    _write_build_info_gen(b_ext, sha1)
    run_scripts, tpu_py, tpu_host = _resolve_non_ctest_scope(str(repo), str(b_ext), "auto")
    assert run_scripts is True
    assert set(TPU_CPU_EXT_TESTS).issubset(set(tpu_py))
    assert tpu_host == TPU_HOST_TEST_BINS

    # Swarm 2 P1-03: nanobind-free workstation cleanly skips test_ext_tpu_parity.py &
    # test_wave9_vr1_bet12.py with WARN, while configured-yet-missing/unimportable fails closed.
    nb_repo = tmp_path / "nb_repo"
    for rel in (
        "hydra3_tpu/tests/test_zero_risk_regressions.py",
        "hydra3_tpu/tests/test_ext_tpu_parity.py",
        "hydra3_tpu/tests/test_wave9_vr1_bet12.py",
    ):
        p = nb_repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("print('ok')\n", encoding="utf-8")
    nb_tpu_bdir = nb_repo / "build" / "hydra3-tpu"
    nb_tpu_bdir.mkdir(parents=True, exist_ok=True)
    (nb_tpu_bdir / "build.ninja").write_text("# no _mahcu_tpu_ext\n", encoding="utf-8")
    (nb_tpu_bdir / "CMakeCache.txt").write_text(
        "HYDRA3_TPU_BUILD_PYTHON:BOOL=ON\n", encoding="utf-8"
    )
    ran_scripts: list[str] = []

    def _fake_capture(cmd, **_kw):
        ran_scripts.append(os.path.relpath(cmd[1], str(nb_repo)))
        return 0, 0.01, "ok\n"

    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "_find_tpu_python", lambda *_a, **_kw: sys.executable)
        mp.setattr(run_check_all, "_has_mahcu_tpu_ext", lambda *_a, **_kw: False)
        mp.setattr(run_check_all, "run_captured", _fake_capture)
        mp.delenv("HYDRA3_TPU_BUILD_DIR", raising=False)
        rc_skip, _, out_skip = _run_tpu_python_tests(
            str(nb_repo),
            (
                "hydra3_tpu/tests/test_zero_risk_regressions.py",
                "hydra3_tpu/tests/test_ext_tpu_parity.py",
            ),
            require_tpu=False,
            require_tpu_host=False,
            built_tpu_bdir=str(nb_tpu_bdir),
        )
    assert rc_skip == 0
    assert ran_scripts == ["hydra3_tpu/tests/test_zero_risk_regressions.py"]
    assert "skipping hydra3_tpu/tests/test_ext_tpu_parity.py" in out_skip
    assert "skipping hydra3_tpu/tests/test_wave9_vr1_bet12.py" in out_skip

    # When _mahcu_tpu_ext target IS configured in build/hydra3-tpu yet missing on disk -> fail closed!
    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "_tpu_cmake_has_target", lambda _d, t: t == "_mahcu_tpu_ext")
        rc_miss, _, out_miss = _run_tpu_python_tests(
            str(nb_repo),
            ("hydra3_tpu/tests/test_ext_tpu_parity.py",),
            require_tpu=False,
            require_tpu_host=False,
            built_tpu_bdir=str(nb_tpu_bdir),
        )
    assert rc_miss == 2 and "missing on disk" in out_miss

    # When _mahcu_tpu_ext target IS configured and .so exists on disk yet is not importable -> fail closed!
    (nb_tpu_bdir / "_mahcu_tpu_ext.cpython-312-x86_64-linux-gnu.so").write_bytes(b"elf")
    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "_tpu_cmake_has_target", lambda _d, t: t == "_mahcu_tpu_ext")
        mp.setattr(run_check_all, "_find_tpu_python", lambda *_a, **_kw: sys.executable)
        mp.setattr(run_check_all, "_has_mahcu_tpu_ext", lambda *_a, **_kw: False)
        rc_unimp, _, out_unimp = _run_tpu_python_tests(
            str(nb_repo),
            ("hydra3_tpu/tests/test_ext_tpu_parity.py",),
            require_tpu=False,
            require_tpu_host=False,
            built_tpu_bdir=str(nb_tpu_bdir),
        )
    assert rc_unimp == 2 and "not importable" in out_unimp


def test_p1_har_01_and_p2_har_05_check_all_strips_affected_and_bad_memcheck_env(
    monkeypatch, tmp_path: Path
) -> None:
    import run_check_all

    # Direct unit checks on _build_child_env.
    env_full = run_check_all._build_child_env(
        {
            "PATH": "/usr/bin",
            "HYDRA3_AFFECTED": "1",
            "HYDRA3_MEMCHECK_BUILD_DIR": "/bad/h100",
        },
        dirty_diff_mismatch=False,
        strip_memcheck_dir=True,
    )
    assert "HYDRA3_AFFECTED" not in env_full
    assert "HYDRA3_MEMCHECK_BUILD_DIR" not in env_full
    assert "HYDRA3_AFFECTED_NO_COMMENT_SKIP" not in env_full
    assert env_full["PATH"] == "/usr/bin"

    env_keep_off = run_check_all._build_child_env(
        {
            "HYDRA3_AFFECTED": "HEAD~1",
            "HYDRA3_MEMCHECK_BUILD_DIR": "off",
        },
        dirty_diff_mismatch=True,
        strip_memcheck_dir=False,
    )
    assert "HYDRA3_AFFECTED" not in env_keep_off
    assert env_keep_off["HYDRA3_MEMCHECK_BUILD_DIR"] == "off"
    assert env_keep_off["HYDRA3_AFFECTED_NO_COMMENT_SKIP"] == "1"

    # E2E through run_check_all.main(): HYDRA3_AFFECTED=1 + incompatible HYDRA3_MEMCHECK_BUILD_DIR
    # while force_full_affected=True MUST strip BOTH env vars and omit --affected on fast & san!
    repo, bdir, _sha1, sha2, _test_rel, _bin_rel, deps_txt, packed = _setup_p1_03_mock_repo(
        tmp_path
    )
    graph_txt, ctest_payload = packed.split("|||", 1)
    assets_dir = repo / "mahcu" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    # Reverted kGitDirty=true at HEAD triggers force_full_affected=True.
    _write_build_info_gen(bdir, sha2, dirty=True, diff_sha="0" * 64)
    # Create incompatible memcheck build dir (arch mismatch -> rejected by _resolve_memcheck_build_dir).
    bad_mc = tmp_path / "build" / "hydra3-h100-mc"
    for d, arch, san_flag in ((bdir, "120a", "OFF"), (bad_mc, "90a", "ON")):
        d.mkdir(parents=True, exist_ok=True)
        (d / "build.ninja").write_text("# mock\n", encoding="utf-8")
        (d / "CMakeCache.txt").write_text(
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "CMAKE_CUDA_ARCHITECTURES:STRING=75\n"
            f"HYDRA3_CUDA_ARCHS:STRING={arch}\n"
            "HYDRA3_HOST_ASAN:BOOL=OFF\n"
            f"HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL={san_flag}\n",
            encoding="utf-8",
        )

    real_run = subprocess.run
    fast_calls: list[tuple[list[str], dict[str, str] | None]] = []
    san_calls: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_affected_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=ctest_payload, stderr="")
        return real_run(cmd, *args, **kwargs)

    def fake_ca_subproc(cmd, *args, **kwargs):
        if cmd[:2] == ["cmake", "--build"] and "--target" not in cmd:
            _write_build_info_gen(bdir, sha2, dirty=False)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) >= 2 and str(cmd[1]).endswith("run_gpu_sanitizers.py"):
            san_calls.append((list(cmd), kwargs.get("env")))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    def fake_run_captured(cmd, *, cwd=None, env=None):
        _ = cwd
        if len(cmd) >= 2 and str(cmd[1]).endswith("run_test_fast.py"):
            fast_calls.append((list(cmd), env))
        return 0, 0.01, ""

    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_AFFECTED", "1")
        mp.setenv("HYDRA3_MEMCHECK_BUILD_DIR", str(bad_mc))
        mp.setattr("_affected_tests.subprocess.run", fake_affected_run)
        mp.setattr(run_check_all, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_check_all, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_check_all, "_prewarm_ctest_discovery", lambda _b: None)
        mp.setattr(run_check_all, "_prebuild_tpu", lambda *_a, **_kw: (0, None, frozenset()))
        mp.setattr(run_check_all, "_run_script_tests", lambda _r: (0, 0.01, ""))
        mp.setattr(run_check_all, "_run_tpu_python_tests", lambda *_a, **_kw: (0, 0.01, ""))
        mp.setattr(run_check_all, "_run_tpu_host_tests", lambda *_a, **_kw: (0, 0.01, ""))
        mp.setattr(run_check_all, "run_captured", fake_run_captured)
        mp.setattr(run_check_all.subprocess, "run", fake_ca_subproc)
        mp.setattr(sys, "argv", ["run_check_all.py", str(bdir), str(assets_dir), "--build"])
        rc = run_check_all.main()
    assert rc == 0
    assert len(fast_calls) == 1 and len(san_calls) == 1
    fast_cmd, fast_env = fast_calls[0]
    san_cmd, san_env = san_calls[0]
    assert "--affected" not in fast_cmd
    assert "--affected" not in san_cmd
    assert isinstance(fast_env, dict) and "HYDRA3_AFFECTED" not in fast_env
    assert "HYDRA3_MEMCHECK_BUILD_DIR" not in fast_env
    assert isinstance(san_env, dict) and "HYDRA3_AFFECTED" not in san_env
    assert "HYDRA3_MEMCHECK_BUILD_DIR" not in san_env


def test_p1_har_02_dirty_lagging_sha_fails_safe_and_prebuild_dirty_mismatch_live(
    monkeypatch, tmp_path: Path
) -> None:
    import run_check_all
    import run_gpu_sanitizers
    import run_test_fast

    # Part A: built_full != head_full AND built_dirty=True (dirty edits at C1 reverted before
    # committing docs-only C2) MUST fail safe to force_full/run_all across all 3 runners!
    repo = tmp_path / "dirty_lag"
    test_rel = "hydra3_cpp/tests/gtest_demo.cu"
    _init_git_repo(repo, {test_rel: _SAMPLE_GTEST_CU, "README.md": "v1\n"})
    sha1 = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "README.md").write_text("v2 docs only\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "docs C2")
    sha2 = _git(repo, "rev-parse", "HEAD").strip()
    assert sha1 != sha2

    bdir = tmp_path / "build" / "hydra3"
    bin_rel = "hydra3_cpp/hydra3_gtest_demo"
    (bdir / "hydra3_cpp").mkdir(parents=True, exist_ok=True)
    (bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")
    (bdir / bin_rel).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(bdir / bin_rel, 0o755)
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    deps_txt = f"obj/gtest_demo.cu.o: #deps 1, deps mtime 1 (VALID)\n    {repo / test_rel}\n\n"
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="obj/gtest_demo.cu.o"]\n'
        f'"0x2" [label="{bin_rel}"]\n'
        '"0x1" -> "0x2"\n'
        "}\n"
    )
    ctest_payload = json.dumps(
        {
            "tests": [
                {
                    "name": "DemoSuite.CaseAlpha",
                    "command": [str(bdir / bin_rel), "--gtest_filter=DemoSuite.CaseAlpha"],
                },
                {
                    "name": "DemoSuite.CaseBeta",
                    "command": [str(bdir / bin_rel), "--gtest_filter=DemoSuite.CaseBeta"],
                },
            ]
        }
    )
    real_run = subprocess.run

    def fake_aff_run(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=ctest_payload, stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("_affected_tests.subprocess.run", fake_aff_run)
    _write_build_info_gen(bdir, sha1, dirty=True, diff_sha="a" * 64)

    eff_ref, force_full, reason = compute_effective_affected_ref(str(repo), str(bdir), None)
    assert eff_ref is None and force_full is True and sha1[:8] in reason

    plan_dir = resolve_affected_binaries(str(repo), str(bdir), [bin_rel], None)
    assert plan_dir.run_all is True and plan_dir.dirty_diff_mismatch is True
    assert sha1[:8] in plan_dir.reason

    # 1. run_test_fast.main() --affected MUST run full ctest (no -R, never skip 0 affected).
    tf_cmds: list[list[str]] = []

    @contextmanager
    def _noop_mps():
        yield

    with monkeypatch.context() as mp:
        mp.setattr(run_test_fast, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_test_fast, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_test_fast, "mps_session", _noop_mps)
        mp.setattr(run_test_fast, "_run_ctest_in_group", lambda c, *, cwd: tf_cmds.append(c) or 0)
        mp.setattr(
            sys,
            "argv",
            ["run_test_fast.py", str(bdir), str(bdir / "ctest_resources.json"), "--affected"],
        )
        assert run_test_fast.main() == 0
    assert len(tf_cmds) == 1 and "-R" not in tf_cmds[0]

    # 2. run_gpu_sanitizers.main() --affected MUST select full bin set (never skip 0 affected).
    san_bins: set[str] = set()
    fake_job = run_gpu_sanitizers.BaseJob(
        "memcheck", "hydra3_gtest_demo", str(bdir / bin_rel), ("--gtest_brief=1",), ()
    )

    def _capture_expand(base_jobs, *_a, **_kw):
        for j in base_jobs:
            san_bins.add(os.path.relpath(j.exe, str(bdir)))
        return [], 0, 0

    with monkeypatch.context() as mp:
        mp.setattr(run_gpu_sanitizers, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_gpu_sanitizers, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_gpu_sanitizers, "build_jobs", lambda *_a, **_kw: [fake_job])
        mp.setattr(run_gpu_sanitizers, "discover_all_cases", lambda _j: {})
        mp.setattr(run_gpu_sanitizers, "_gpu_vram_mb", lambda: (8192, 8192))
        mp.setattr(run_gpu_sanitizers, "expand_shards", _capture_expand)
        mp.setattr(run_gpu_sanitizers, "_run_phase", lambda *_a, **_kw: None)
        mp.setattr(
            run_gpu_sanitizers,
            "_probe_san_caps",
            lambda _s: run_gpu_sanitizers.SanCaps(True, True, True, True, False, (2026, 4)),
        )
        mp.setattr(run_gpu_sanitizers, "_san_env_sig", lambda *_a, **_kw: "sig")
        mp.setenv("HYDRA3_SANITIZER_BIN", "/bin/true")
        mp.setenv("HYDRA3_MEMCHECK_BUILD_DIR", "off")
        mp.setattr(
            sys,
            "argv",
            ["run_gpu_sanitizers.py", str(bdir), str(assets_dir), "--affected"],
        )
        assert run_gpu_sanitizers.main() == 0
    assert san_bins == {bin_rel}

    # 3. run_check_all._prebuild() MUST perform full cmake --build (ran_full=True).
    build_cmds: list[list[str]] = []

    def _fake_pb_full(cmd, *args, **kwargs):
        if cmd[:2] == ["cmake", "--build"]:
            build_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return fake_aff_run(cmd, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "find_repo_root", lambda _p: str(repo))
        mp.setattr(subprocess, "run", _fake_pb_full)
        rc_pb, ran_full, dirty_mm = run_check_all._prebuild(str(bdir), "auto", 2)
    assert rc_pb == 0 and ran_full is True and dirty_mm is True
    assert build_cmds and build_cmds[0][:2] == ["cmake", "--build"]

    # Part B: Pre-build resolve_affected_* receives raw_ref (is_auto_ref=True) so
    # plan.dirty_diff_mismatch stays live and prevents comment-only skip after overwriting build_info!
    _write_build_info_gen(bdir, sha2, dirty=True, diff_sha="0" * 64)
    (repo / test_rel).write_text("// comment-only edit\n" + _SAMPLE_GTEST_CU, encoding="utf-8")

    # Verify _prebuild sees dirty_diff_mismatch=True and passes it out (never comment-skips).
    ninja_cmds: list[list[str]] = []

    def _fake_ninja_pb(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" not in cmd:
            ninja_cmds.append(list(cmd))
            # Overwrite build_info_gen.cpp with current diff hash as Ninja would during build.
            cur_diff = real_run(
                ["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, check=True
            ).stdout
            _write_build_info_gen(
                bdir, sha2, dirty=True, diff_sha=hashlib.sha256(cur_diff).hexdigest()
            )
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return fake_aff_run(cmd, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "find_repo_root", lambda _p: str(repo))
        mp.setattr(subprocess, "run", _fake_ninja_pb)
        rc_pb2, ran_full2, dirty_mm2 = run_check_all._prebuild(str(bdir), "auto", 2)
    assert rc_pb2 == 0 and ran_full2 is False and dirty_mm2 is True
    assert ninja_cmds and bin_rel in ninja_cmds[0]

    # Verify run_test_fast.main() --build --affected also keeps dirty_diff_mismatch live pre- & post-build.
    _write_build_info_gen(bdir, sha2, dirty=True, diff_sha="0" * 64)
    tf_cmds2: list[list[str]] = []

    def _fake_tf_build(build_dir: str, targets: list[str] | None, _jobs: int) -> int:
        _ = targets
        cur_diff = subprocess.run(
            ["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, check=True
        ).stdout
        _write_build_info_gen(
            Path(build_dir), sha2, dirty=True, diff_sha=hashlib.sha256(cur_diff).hexdigest()
        )
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(run_test_fast, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_test_fast, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_test_fast, "mps_session", _noop_mps)
        mp.setattr(run_test_fast, "_build_targets", _fake_tf_build)
        mp.setattr(run_test_fast, "_run_ctest_in_group", lambda c, *, cwd: tf_cmds2.append(c) or 0)
        mp.setattr(
            sys,
            "argv",
            [
                "run_test_fast.py",
                str(bdir),
                str(bdir / "ctest_resources.json"),
                "--build",
                "--affected",
            ],
        )
        assert run_test_fast.main() == 0
    assert len(tf_cmds2) == 1

    # Verify run_gpu_sanitizers.main() --build --affected keeps dirty_diff_mismatch live too.
    _write_build_info_gen(bdir, sha2, dirty=True, diff_sha="0" * 64)
    san_bins2: set[str] = set()

    def _fake_san_build(build_dir: str, rel_bins: list[str], _jobs: int) -> int:
        _ = rel_bins
        cur_diff = subprocess.run(
            ["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, check=True
        ).stdout
        _write_build_info_gen(
            Path(build_dir), sha2, dirty=True, diff_sha=hashlib.sha256(cur_diff).hexdigest()
        )
        return 0

    def _capture_expand2(base_jobs, *_a, **_kw):
        for j in base_jobs:
            san_bins2.add(os.path.relpath(j.exe, str(bdir)))
        return [], 0, 0

    with monkeypatch.context() as mp:
        mp.setattr(run_gpu_sanitizers, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_gpu_sanitizers, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_gpu_sanitizers, "_build_ninja_bins", _fake_san_build)
        mp.setattr(run_gpu_sanitizers, "build_jobs", lambda *_a, **_kw: [fake_job])
        mp.setattr(run_gpu_sanitizers, "discover_all_cases", lambda _j: {})
        mp.setattr(run_gpu_sanitizers, "_gpu_vram_mb", lambda: (8192, 8192))
        mp.setattr(run_gpu_sanitizers, "expand_shards", _capture_expand2)
        mp.setattr(run_gpu_sanitizers, "_run_phase", lambda *_a, **_kw: None)
        mp.setattr(
            run_gpu_sanitizers,
            "_probe_san_caps",
            lambda _s: run_gpu_sanitizers.SanCaps(True, True, True, True, False, (2026, 4)),
        )
        mp.setattr(run_gpu_sanitizers, "_san_env_sig", lambda *_a, **_kw: "sig")
        mp.setenv("HYDRA3_SANITIZER_BIN", "/bin/true")
        mp.setenv("HYDRA3_MEMCHECK_BUILD_DIR", "off")
        mp.setattr(
            sys,
            "argv",
            ["run_gpu_sanitizers.py", str(bdir), str(assets_dir), "--build", "--affected"],
        )
        assert run_gpu_sanitizers.main() == 0
    assert san_bins2 == {bin_rel}


def test_p2_har_01_04_06_memcheck_ref_ext_required_and_not_built_ext_triggers(
    monkeypatch, tmp_path: Path
) -> None:
    import run_check_all

    # P2-HAR-01: Phase 0b _prebuild_memcheck receives affected_ref ("auto"), NOT bdir's eff_ref,
    # so mc_bdir detects its own deeper SHA lag (mc@C1 vs bdir@C2 vs HEAD@C3).
    repo = tmp_path / "mc_lag_repo"
    file_a = "hydra3_cpp/tests/gtest_a.cu"
    file_b = "hydra3_cpp/tests/gtest_b.cu"
    _init_git_repo(repo, {file_a: "int a = 1;\n", file_b: "int b = 1;\n"})
    sha1 = _git(repo, "rev-parse", "HEAD").strip()
    (repo / file_a).write_text("int a = 2;\n", encoding="utf-8")
    _git(repo, "add", file_a)
    _git(repo, "commit", "-q", "-m", "edit a C2")
    sha2 = _git(repo, "rev-parse", "HEAD").strip()
    (repo / file_b).write_text("int b = 2;\n", encoding="utf-8")
    _git(repo, "add", file_b)
    _git(repo, "commit", "-q", "-m", "edit b C3")

    bdir = tmp_path / "mc_out" / "hydra3"
    mc_bdir = tmp_path / "mc_out" / "hydra3-san-memcheck"
    assets_dir = tmp_path / "mc_out" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for d in (bdir, mc_bdir):
        d.mkdir(parents=True, exist_ok=True)
        (d / "build.ninja").write_text("# mock\n", encoding="utf-8")
    _write_build_info_gen(bdir, sha2, dirty=False)
    _write_build_info_gen(mc_bdir, sha1, dirty=False)

    seen_mc_refs: list[str | None] = []
    real_run = subprocess.run

    def _fake_ca_san_only(cmd, *args, **kwargs):
        if len(cmd) >= 2 and str(cmd[1]).endswith("run_gpu_sanitizers.py"):
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real_run(cmd, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "ensure_mem_guarded_scope", lambda *_a, **_kw: None)
        mp.setattr(run_check_all, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_check_all, "_resolve_memcheck_build_dir", lambda _b: (str(mc_bdir), False))
        mp.setattr(run_check_all, "_resolve_non_ctest_scope", lambda *_a: (False, (), ()))
        mp.setattr(run_check_all, "_prebuild", lambda *_a, **_kw: (0, False, False))
        mp.setattr(
            run_check_all,
            "_prebuild_memcheck",
            lambda *_a, affected_ref=None, **_kw: seen_mc_refs.append(affected_ref) or 0,
        )
        mp.setattr(run_check_all, "_prewarm_ctest_discovery", lambda _b: None)
        mp.setattr(run_check_all, "run_captured", lambda *_a, **_kw: (0, 0.01, ""))
        mp.setattr(run_check_all.subprocess, "run", _fake_ca_san_only)
        mp.setattr(
            sys,
            "argv",
            ["run_check_all.py", str(bdir), str(assets_dir), "--build", "--affected"],
        )
        assert run_check_all.main() == 0
    assert seen_mc_refs == ["auto"]

    # Also verify real _prebuild_memcheck with mc@C1 catches BOTH bin_a (C1..C2) and bin_b (C2..C3).
    bin_a, bin_b = "hydra3_cpp/gtest_a", "hydra3_cpp/gtest_b"
    deps_txt = (
        f"obj/a.o: #deps 1, deps mtime 1 (VALID)\n    {repo / file_a}\n\n"
        f"obj/b.o: #deps 1, deps mtime 1 (VALID)\n    {repo / file_b}\n\n"
    )
    graph_txt = (
        "digraph ninja {\n"
        '"0x1" [label="obj/a.o"]\n'
        '"0x2" [label="obj/b.o"]\n'
        f'"0x3" [label="{bin_a}"]\n'
        f'"0x4" [label="{bin_b}"]\n'
        '"0x1" -> "0x3"\n'
        '"0x2" -> "0x4"\n'
        "}\n"
    )
    mc_ninja_cmds: list[list[str]] = []

    def _fake_mc_subproc(cmd, *args, **kwargs):
        if cmd[:1] == ["ninja"] and "-t" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
            )
        if cmd[:1] == ["ninja"]:
            mc_ninja_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real_run(cmd, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(run_check_all, "find_repo_root", lambda _p: str(repo))
        mp.setattr(run_check_all, "_memcheck_gpu_bins", lambda *_a: [bin_a, bin_b])
        mp.setattr(subprocess, "run", _fake_mc_subproc)
        rc_mc = run_check_all._prebuild_memcheck(
            str(bdir),
            str(mc_bdir),
            str(assets_dir),
            full=False,
            affected_ref="auto",
            build_jobs=2,
        )
        mc_ninja_bdir_ref: list[list[str]] = []

        def _fake_mc_bdir_ref(cmd, *args, **kwargs):
            if cmd[:1] == ["ninja"] and "-t" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=(deps_txt if "deps" in cmd else graph_txt), stderr=""
                )
            if cmd[:1] == ["ninja"]:
                mc_ninja_bdir_ref.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return real_run(cmd, *args, **kwargs)

        mp.setattr(subprocess, "run", _fake_mc_bdir_ref)
        rc_mc_stale = run_check_all._prebuild_memcheck(
            str(bdir),
            str(mc_bdir),
            str(assets_dir),
            full=False,
            affected_ref=f"{sha2}..HEAD",
            build_jobs=2,
        )
    assert rc_mc == 0 and mc_ninja_cmds
    assert bin_a in mc_ninja_cmds[0] and bin_b in mc_ninja_cmds[0]
    # Negative proof: passing bdir's sha2..HEAD would have missed bin_a from C1..C2!
    assert rc_mc_stale == 0 and mc_ninja_bdir_ref
    assert bin_a not in mc_ninja_bdir_ref[0] and bin_b in mc_ninja_bdir_ref[0]

    # P2-HAR-04: All 3 hard-_mahcu_tpu_ext tests are gated in _TPU_EXT_REQUIRED_TESTS.
    for rel in (
        "hydra3_tpu/tests/test_wave8_pipeline.py",
        "hydra3_tpu/tests/test_wave85_trainer_eval.py",
        "hydra3_tpu/tests/test_edit_scorer_vmem.py",
        "hydra3_tpu/tests/test_wave9_vr1_bet12.py",
        *TPU_CPU_EXT_TESTS,
    ):
        assert rel in run_check_all._TPU_EXT_REQUIRED_TESTS

    # P2-HAR-06: _NOT_BUILT / ctest failure MUST NOT drop test_ext_tpu_parity.py when ext/* edited.
    ext_repo = tmp_path / "ext_not_built"
    ext_rel = "hydra3_tpu/hydra3_tpu/ext/mortal_net.py"
    _init_git_repo(ext_repo, {ext_rel: "v = 1\n"})
    (ext_repo / ext_rel).write_text("v = 2\n", encoding="utf-8")
    ext_bdir = tmp_path / "ext_build" / "hydra3"
    ext_bdir.mkdir(parents=True, exist_ok=True)
    (ext_bdir / "build.ninja").write_text("# mock\n", encoding="utf-8")

    def _fake_not_built(cmd, *args, **kwargs):
        if cmd[:2] == ["ctest", "--show-only=json-v1"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='{"tests": [{"name": "v72_rl_NOT_BUILT", "command": ["false"]}]}',
                stderr="",
            )
        return real_run(cmd, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr("_affected_tests.subprocess.run", _fake_not_built)
        plan_nb = resolve_affected_ctests(str(ext_repo), str(ext_bdir), None)
        assert plan_nb.run_all is True
        assert set(TPU_CPU_EXT_TESTS).issubset(set(plan_nb.affected_tpu_tests))
        run_scripts, tpu_py, tpu_host = _resolve_non_ctest_scope(
            str(ext_repo), str(ext_bdir), "auto"
        )
        assert run_scripts is True
        assert set(TPU_CPU_EXT_TESTS).issubset(set(tpu_py))
        assert tpu_host == TPU_HOST_TEST_BINS


def test_p2_har_02_03_07_08_and_p3_har_02_mt_signals_uuid_mps_and_env_cache(
    monkeypatch, tmp_path: Path
) -> None:
    import _mps
    import run_gpu_sanitizers as rgs
    import run_test_fast

    # P3-HAR-02: HYDRA3_AFFECTED_NO_COMMENT_SKIP is excluded from sanitizer cache ambient env.
    assert "HYDRA3_AFFECTED_NO_COMMENT_SKIP" in rgs._RUNNER_CONTROL_ENV_KEYS
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_AFFECTED_NO_COMMENT_SKIP", "1")
        assert all(k != "HYDRA3_AFFECTED_NO_COMMENT_SKIP" for k, _ in rgs._ambient_hydra_env())

    # P2-HAR-03: active_gpu_selector expands unique abbreviated GPU-/MIG- UUID prefixes.
    full_gpu0 = "GPU-1111aaaa-2222-3333-4444-555566667777"
    full_gpu1 = "GPU-9999bbbb-2222-3333-4444-555566667777"
    full_mig0 = "MIG-1111aaaa-0000-1111-2222-333344445555"
    with monkeypatch.context() as mp:
        mp.setattr(
            _mps,
            "_enumerate_gpu_uuids",
            lambda: ({0: full_gpu0, 1: full_gpu1}, [full_gpu0, full_gpu1, full_mig0]),
        )
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "GPU-1111"}) == full_gpu0
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "MIG-1111"}) == full_mig0
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": full_gpu1}) == full_gpu1
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "GPU-"}) == 0
    # Ambiguous prefix MUST NOT guess the wrong GPU.
    ambig_a = "GPU-aaaa1111-0000-0000-0000-000000000001"
    ambig_b = "GPU-aaaa2222-0000-0000-0000-000000000002"
    with monkeypatch.context() as mp:
        mp.setattr(
            _mps, "_enumerate_gpu_uuids", lambda: ({0: ambig_a, 1: ambig_b}, [ambig_a, ambig_b])
        )
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "GPU-aaaa"}) == "GPU-aaaa"

    # P2-HAR-08: HYDRA3_MPS_PROTOCOL=3 reuses healthy fallback v2 daemon on pre-r595 hosts,
    # and _stop_persistent_mps_locked passes v2 env (no PROTO=3) into v2 quit fallback.
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_MPS_PROTOCOL", "3")
        mp.setattr(_mps, "_supports_mps_v3", lambda _c: False)
        assert _mps._proto_matches_requested(2, "/fake/ctrl") is True
        assert _mps._proto_matches_requested(3, "/fake/ctrl") is False
        mp.setattr(_mps, "_supports_mps_v3", lambda _c: True)
        assert _mps._proto_matches_requested(2, "/fake/ctrl") is False
        assert _mps._proto_matches_requested(3, "/fake/ctrl") is True

    stale_root = tmp_path / "stale_v3_mps"
    stale_pipe = stale_root / "pipe"
    stale_pipe.mkdir(parents=True)
    _mps._write_state(
        str(stale_root),
        {"protocol": 3, "ctrl_pipe_dir": str(stale_pipe), "unit": ""},
    )
    quit_envs: list[dict[str, str]] = []
    with monkeypatch.context() as mp:
        mp.setenv(_mps._PROTO_K, "3")
        mp.setattr(_mps, "_binary_supports_mps_v3", lambda _c: False)
        mp.setattr(_mps, "_terminate_mps_daemons", lambda *_a, **_kw: None)
        mp.setattr(
            _mps,
            "_run_q",
            lambda _cmd, *, env=None, **_kw: quit_envs.append(dict(env or {})) or 0,
        )
        _mps._stop_persistent_mps_locked(str(stale_root), "/fake/ctrl")
    assert quit_envs and _mps._PROTO_K not in quit_envs[0]

    # P2-HAR-02 + P2-HAR-07: Real multi-threaded 2nd OS SIGTERM during kill_all_active MUST NOT
    # abort mps_terminate_client_tree(), MUST reap child before MPS exit, AND MUST close nvml_mon!
    nvml_closed = False
    bg_stop = threading.Event()

    class _ThreadedDummyNvml:
        def __init__(self, _sel=0) -> None:
            self.last_free_vram_mb = 8192
            self._thr: threading.Thread | None = None

        def start(self) -> None:
            self._thr = threading.Thread(target=lambda: bg_stop.wait(5.0), daemon=True)
            self._thr.start()

        def close(self) -> None:
            nonlocal nvml_closed
            nvml_closed = True
            bg_stop.set()
            if self._thr is not None:
                self._thr.join(timeout=1.0)

        def poll_once(self):
            return 12288, 8192, 0

        def register_job(self, *_a, **_kw) -> None:
            pass

        def unregister_job(self, *_a, **_kw):
            return 128, 256

        def job_usage_mb(self, _pgid: int):
            return 128, 256

    shard = rgs.ShardJob(
        "memcheck", "mt_sig_test", "/bin/true", (), (), ("k1",), (), 1.0, None, True
    )
    caps = rgs.SanCaps(True, True, True, True, False, (2026, 4))
    mps_term_completed: list[int] = []
    spawned: list[subprocess.Popen[str]] = []
    mps_exited_clean = False

    @contextmanager
    def _mt_mps():
        nonlocal mps_exited_clean
        prev_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(tmp_path / "mt_pipe")
        try:
            yield
        finally:
            mps_exited_clean = bool(spawned and all(p.poll() is not None for p in spawned))
            if prev_pipe is None:
                os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            else:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = prev_pipe

    def _mt_sleeper(_slot, sh, *_a, active_procs=None, proc_lock=None, on_spawn=None, **_kw):
        p = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        spawned.append(p)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.add(p)
        if on_spawn is not None:
            on_spawn(p.pid)
        sig_timer = threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM))
        sig_timer.start()
        try:
            out, _ = p.communicate(timeout=30)
            return sh, p.returncode, 0.1, out or "", 0, 0
        finally:
            sig_timer.cancel()
            if active_procs is not None and proc_lock is not None:
                with proc_lock:
                    active_procs.discard(p)

    def _real_2nd_sigterm_mps_term(pid: int) -> list[int]:
        # Fire real OS SIGTERM from a background thread (bypasses pthread_sigmask on Linux!).
        t = threading.Thread(
            target=lambda: (time.sleep(0.02), os.kill(os.getpid(), signal.SIGTERM)),
            daemon=True,
        )
        t.start()
        time.sleep(0.12)
        t.join(timeout=1.0)
        mps_term_completed.append(pid)
        return [pid]

    with monkeypatch.context() as mp:
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setattr(rgs, "mps_session", _mt_mps)
        mp.setattr(rgs, "NvmlMonitor", _ThreadedDummyNvml)
        mp.setattr(rgs, "run_shard", _mt_sleeper)
        mp.setattr(rgs, "mps_terminate_client_tree", _real_2nd_sigterm_mps_term)
        got_code: object = None
        try:
            rgs._run_phase(
                "mem/init/sync",
                [shard],
                1,
                1024,
                1024,
                "/bin/true",
                caps,
                2,
                0,
                8,
                30.0,
                False,
                {},
                str(tmp_path / "mt_timings.json"),
                [],
                [],
                [],
                use_mps=True,
            )
        except SystemExit as exc:
            got_code = exc.code
    assert got_code == 128 + signal.SIGTERM
    assert spawned and mps_term_completed == [spawned[0].pid]
    assert mps_exited_clean is True
    assert nvml_closed is True

    # P2-HAR-07: nvml_mon.close() MUST run even if poll_once() fails right after start().
    poll_fail_closed = False

    class _PollFailNvml:
        def __init__(self, _sel=0) -> None:
            self.last_free_vram_mb = None

        def start(self) -> None:
            pass

        def poll_once(self):
            raise SystemExit(128 + signal.SIGTERM)

        def close(self) -> None:
            nonlocal poll_fail_closed
            poll_fail_closed = True

    with monkeypatch.context() as mp:
        mp.setattr(rgs, "NvmlMonitor", _PollFailNvml)
        got_poll_exc: object = None
        try:
            rgs._run_phase(
                "racecheck",
                [shard],
                1,
                1024,
                1024,
                "/bin/true",
                caps,
                2,
                0,
                8,
                30.0,
                False,
                {},
                str(tmp_path / "poll_fail_timings.json"),
                [],
                [],
                [],
                use_mps=False,
            )
        except SystemExit as exc:
            got_poll_exc = exc.code
    assert got_poll_exc == 128 + signal.SIGTERM and poll_fail_closed is True

    # P2-HAR-07: run_test_fast post-rc=0 orphan grace MUST NOT swallow SIGTERM.
    ready_file = tmp_path / "orphan_ready"
    orphan_code = (
        "import pathlib, subprocess, sys, time; "
        f"rf = {str(ready_file)!r}; "
        "subprocess.Popen([sys.executable, '-c', "
        "f'import pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        'pathlib.Path({rf!r}).write_text("1"); time.sleep(30)\']); '
        "t0 = time.monotonic()\n"
        "while not pathlib.Path(rf).exists() and time.monotonic() - t0 < 5.0: time.sleep(0.01)\n"
        "sys.exit(0)"
    )
    orphan_pgid: list[int] = []
    real_tf_term = run_test_fast._terminate_proc_group

    def _sigterm_during_orphan_grace(p, *, use_mps: bool, grace_s: float = 1.5) -> None:
        orphan_pgid.append(p.pid)
        sig_timer = threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM))
        sig_timer.start()
        try:
            real_tf_term(p, use_mps=use_mps, grace_s=max(grace_s, 0.5))
        finally:
            sig_timer.cancel()

    with monkeypatch.context() as mp:
        mp.setattr(run_test_fast, "_terminate_proc_group", _sigterm_during_orphan_grace)
        orphan_exit: object = None
        try:
            run_test_fast._run_ctest_in_group([sys.executable, "-c", orphan_code], cwd=str(ROOT))
        except SystemExit as exc:
            orphan_exit = exc.code
    assert orphan_exit == 128 + signal.SIGTERM
    assert orphan_pgid and run_test_fast._pgid_has_live_procs(orphan_pgid[0]) is False

    # P2-HAR-07 (_mps._ephemeral_mps_session): 2nd SIGTERM during _stop_mps MUST NOT abort
    # _terminate_mps_daemons or env restoration.
    eph_term_called = False

    def _eph_run_q(cmd, *, env=None, inp=None, timeout=5.0):
        _ = cmd, env, timeout
        if inp == b"quit\n":
            t = threading.Thread(
                target=lambda: (time.sleep(0.02), os.kill(os.getpid(), signal.SIGTERM)),
                daemon=True,
            )
            t.start()
            time.sleep(0.10)
            t.join(timeout=1.0)
        return 0

    def _eph_term_daemons(_pipe: str, *, grace_s: float = 0.5) -> None:
        nonlocal eph_term_called
        _ = grace_s
        eph_term_called = True

    with monkeypatch.context() as mp:
        mp.setenv("TMPDIR", str(tmp_path))
        mp.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        mp.delenv(_mps._PIPE_K, raising=False)
        mp.setattr(_mps, "_binary_supports_mps_v3", lambda _c: False)
        mp.setattr(_mps, "_run_q", _eph_run_q)
        mp.setattr(_mps, "_terminate_mps_daemons", _eph_term_daemons)
        eph_exit: object = None
        try:
            with _mps._ephemeral_mps_session("/fake/ctrl"):
                assert _mps._PIPE_K in os.environ
                os.kill(os.getpid(), signal.SIGTERM)
        except SystemExit as exc:
            eph_exit = exc.code
        assert eph_exit == 128 + signal.SIGTERM
        assert eph_term_called is True
        assert _mps._PIPE_K not in os.environ
