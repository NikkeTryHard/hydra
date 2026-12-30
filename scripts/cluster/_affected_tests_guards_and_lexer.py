from __future__ import annotations

import os
import subprocess
from pathlib import Path

from _affected_tests import (
    TPU_CPU_CORE_TESTS,
    TPU_HOST_TEST_BINS,
    _read_built_git_sha,
    _scan_directive,
    _tokenize_cpp23,
    is_comment_or_ws_only_cpp_diff,
    resolve_affected_binaries,
    resolve_affected_ctests,
)
from _affected_tests_common import (
    _SAMPLE_GTEST_CU,
    _git,
    _init_git_repo,
    _write_build_info_gen,
)
from run_check_all import (
    _memcheck_cache_matches,
    _prebuild_tpu,
    _resolve_memcheck_build_dir,
    _resolve_non_ctest_scope,
    _run_tpu_python_tests,
    _tpu_cmake_has_target,
    _tpu_cpu_env,
)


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
