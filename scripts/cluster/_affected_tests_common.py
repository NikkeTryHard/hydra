from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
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
