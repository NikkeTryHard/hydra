from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from _affected_tests import (
    TPU_CPU_EXT_TESTS,
    TPU_HOST_TEST_BINS,
    resolve_affected_ctests,
)
from _affected_tests_common import _git, _init_git_repo, _write_build_info_gen
from run_check_all import _resolve_non_ctest_scope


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
