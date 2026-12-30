from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

from _affected_tests import (
    TPU_CPU_CORE_TESTS,
    TPU_CPU_EXT_TESTS,
    _scan_directive,
    _tokenize_cpp23,
    compute_effective_affected_ref,
    resolve_affected_binaries,
    resolve_affected_non_ctest,
)
from _affected_tests_common import (
    _SAMPLE_GTEST_CU,
    ROOT,
    _git,
    _setup_p1_03_mock_repo,
    _write_build_info_gen,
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
