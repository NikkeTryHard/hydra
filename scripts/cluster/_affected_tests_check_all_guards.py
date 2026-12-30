from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from _affected_tests import TPU_CPU_EXT_TESTS, TPU_HOST_TEST_BINS
from _affected_tests_common import (
    _git,
    _init_git_repo,
    _setup_p1_03_mock_repo,
    _write_build_info_gen,
)
from run_check_all import (
    _resolve_memcheck_build_dir,
    _resolve_non_ctest_scope,
    _run_tpu_python_tests,
    _tpu_cmake_has_target,
)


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
