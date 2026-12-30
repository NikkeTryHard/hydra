from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from _affected_tests import compute_effective_affected_ref, resolve_affected_binaries
from _affected_tests_common import (
    _SAMPLE_GTEST_CU,
    _git,
    _init_git_repo,
    _write_build_info_gen,
)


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
