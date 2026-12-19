"""Unit tests for the unified versioned Colab TPU v6e-1 launcher."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_PATH = REPO_ROOT / "v7" / "v7.2" / "infra" / "colab_v721_launcher.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


launcher = _load_module("colab_v721_launcher", LAUNCHER_PATH)


def test_resolve_local_git_sha_matches_live_head() -> None:
    expected = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    resolved = launcher.resolve_local_git_sha(REPO_ROOT)
    assert resolved == expected
    assert resolved != "9f7e8d20"
    assert resolved.lower() != "unknown"


def test_resolve_local_git_sha_fails_closed_outside_git_repo(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Failed to resolve live git SHA"):
        launcher.resolve_local_git_sha(tmp_path)


def test_build_remote_env_unified_xla_cache_and_explain_misses() -> None:
    live_sha = launcher.resolve_local_git_sha(REPO_ROOT)
    env_default = launcher.build_remote_env(repo_root=REPO_ROOT)
    assert env_default["JAX_COMPILATION_CACHE_DIR"] == "/content/xla_cache_v721"
    assert env_default["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
    assert env_default["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] == "-1"
    assert env_default["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] == "all"
    assert env_default["HYDRA3_GIT_SHA"] == live_sha
    assert env_default["PYTHONPATH"] == "/content/hydra3/hydra3_tpu:/content/build_mahcu_tpu"
    assert "JAX_EXPLAIN_CACHE_MISSES" not in env_default

    env_explain = launcher.build_remote_env(repo_root=REPO_ROOT, explain_cache_misses=True)
    assert env_explain["JAX_EXPLAIN_CACHE_MISSES"] == "1"


def test_save_every_guard_enforces_preemption_budget() -> None:
    assert launcher.enforce_save_every(160) == 160
    assert launcher.enforce_save_every(80) == 80

    with pytest.raises(ValueError, match="Refusing --save-every 320 > 160"):
        launcher.enforce_save_every(320)

    with pytest.raises(ValueError, match="Refusing --save-every 0"):
        launcher.enforce_save_every(0)

    assert launcher.enforce_save_every(320, clamp=True) == 160
    assert launcher.enforce_save_every(320, allow_sparse_saves=True) == 320
    assert launcher.enforce_save_every(0, allow_sparse_saves=True) == 0


def test_build_train_cmd_guards_extra_args_and_forbidden_seeds() -> None:
    cmd = launcher.build_train_cmd(out_dir="/content/runs/v722_s1_test", preset="21m")
    assert cmd[2] == "/content/hydra3/hydra3_tpu/scripts/train_tpu_v72.py"
    save_idx = cmd.index("--save-every")
    assert cmd[save_idx + 1] == "160"

    with pytest.raises(ValueError, match="Refusing --save-every 320 > 160"):
        launcher.build_train_cmd(out_dir="/content/runs/v722_s1_test", save_every=320)

    with pytest.raises(ValueError, match="Refusing --save-every 320 > 160"):
        launcher.build_train_cmd(
            out_dir="/content/runs/v722_s1_test",
            save_every=160,
            extra_args=["--save-every=320"],
        )

    clamped = launcher.build_train_cmd(
        out_dir="/content/runs/v722_s1_test",
        save_every=160,
        clamp_save_every=True,
        extra_args=["--save-every=320"],
    )
    assert "--save-every=160" in clamped

    sparse_ok = launcher.build_train_cmd(
        out_dir="/content/runs/v722_s1_test",
        save_every=320,
        allow_sparse_saves=True,
    )
    assert sparse_ok[sparse_ok.index("--save-every") + 1] == "320"

    with pytest.raises(ValueError, match="reserved for evaluation"):
        launcher.build_train_cmd(out_dir="/content/runs/v722_s1_test", seed=81000)

    injected = launcher.enforce_training_cmd_save_every(
        ["python3", "/content/hydra3/hydra3_tpu/scripts/train_tpu_v72.py", "--preset", "21m"]
    )
    assert injected[-2:] == ["--save-every", "160"]


def test_build_eval_search_cmd_enables_clearml_by_default() -> None:
    cmd = launcher.build_eval_search_cmd(
        cand_ckpt="/content/runs/s2c/actor.eval_ema.safetensors",
        privq_ckpt="/content/runs/s2c/privq.ema.safetensors",
        json_out="/content/runs/eval_s1/f1b.json",
        clearml_name="v722_f1b_test",
    )
    assert cmd[2] == "/content/hydra3/hydra3_tpu/scripts/eval_search_tpu.py"
    assert "--clearml-log" in cmd
    assert cmd[cmd.index("--clearml-project") + 1] == "Hydra3/v7.2"
    assert cmd[cmd.index("--clearml-name") + 1] == "v722_f1b_test"
    assert cmd[cmd.index("--json-out") + 1] == "/content/runs/eval_s1/f1b.json"

    with pytest.raises(ValueError, match="--clearml-log requires"):
        launcher.build_eval_search_cmd(
            cand_ckpt="/content/runs/s2c/actor.eval_ema.safetensors",
            json_out="",
        )

    cmd_no_cml = launcher.build_eval_search_cmd(
        cand_ckpt="/content/runs/s2c/actor.eval_ema.safetensors",
        json_out="/content/runs/eval_s1/f1b.json",
        clearml_log=False,
    )
    assert "--clearml-log" not in cmd_no_cml


def test_rendered_runner_writes_atomic_manifest_and_exit_files_on_success(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_ok"
    cache_dir = tmp_path / "xla_cache_v721"
    fake_repo = tmp_path / "repo"
    (fake_repo / "hydra3_tpu").mkdir(parents=True)
    probe_out = tmp_path / "env_probe.json"
    live_sha = launcher.resolve_local_git_sha(REPO_ROOT)

    child_code = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(probe_out)!r}).write_text(json.dumps({{"
        "'sha': os.environ['HYDRA3_GIT_SHA'], "
        "'cache': os.environ['JAX_COMPILATION_CACHE_DIR'], "
        "'xla_all': os.environ['JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES'], "
        "'explain': os.environ.get('JAX_EXPLAIN_CACHE_MISSES', ''), "
        "}))"
    )
    script_text = launcher.render_remote_runner_script(
        run_name="v722_s1_smoke",
        stage="zero_rl_s2",
        run_dir=str(run_dir),
        cmd=[sys.executable, "-c", child_code],
        xla_cache_dir=str(cache_dir),
        repo_root=REPO_ROOT,
        remote_repo=str(fake_repo),
        work_dir=str(tmp_path),
        explain_cache_misses=True,
        clearml_project="Hydra3/v7.2",
        clearml_tags=("v7.2.2", "tpu", "smoke"),
    )
    script_path = tmp_path / "runner_ok.py"
    script_path.write_text(script_text, encoding="utf-8")

    res = subprocess.run(
        [sys.executable, str(script_path)], check=False, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr

    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    for req_key in (
        "run_name",
        "stage",
        "fleet",
        "hardware",
        "git_sha",
        "started_at",
        "cmd",
        "xla_cache_dir",
        "clearml_project",
        "clearml_tags",
    ):
        assert req_key in manifest
    assert manifest["run_name"] == "v722_s1_smoke"
    assert manifest["stage"] == "zero_rl_s2"
    assert manifest["fleet"] == "colab_tpu"
    assert manifest["hardware"] == "Colab TPU v6e-1"
    assert manifest["git_sha"] == live_sha
    assert manifest["xla_cache_dir"] == str(cache_dir)
    assert manifest["clearml_project"] == "Hydra3/v7.2"
    assert manifest["clearml_tags"] == ["v7.2.2", "tpu", "smoke"]

    assert (fake_repo / "hydra3_tpu" / ".git_sha").read_text(encoding="utf-8").strip() == live_sha
    probe = json.loads(probe_out.read_text(encoding="utf-8"))
    assert probe == {
        "sha": live_sha,
        "cache": str(cache_dir),
        "xla_all": "all",
        "explain": "1",
    }

    assert (run_dir / "train.exitcode").read_text(encoding="utf-8").strip() == "0"
    run_exit = json.loads((run_dir / "run_exit.json").read_text(encoding="utf-8"))
    assert run_exit["exit_code"] == 0
    assert run_exit["run_name"] == "v722_s1_smoke"
    assert run_exit["stage"] == "zero_rl_s2"
    assert run_exit["wall_s"] >= 0.0
    assert run_exit["finished_at"]
    assert not (run_dir / "train.pid").exists()


def test_rendered_runner_writes_exit_files_on_failure_and_crash(tmp_path: Path) -> None:
    live_sha = launcher.resolve_local_git_sha(REPO_ROOT)

    # Case 1: non-zero subprocess exit code
    run_fail = tmp_path / "run_fail"
    script_fail = tmp_path / "runner_fail.py"
    script_fail.write_text(
        launcher.render_remote_runner_script(
            run_name="v722_fail_case",
            stage="eval",
            run_dir=str(run_fail),
            cmd=[sys.executable, "-c", "import sys; sys.exit(37)"],
            xla_cache_dir=str(tmp_path / "xla_cache_v721"),
            git_sha=live_sha,
            work_dir=str(tmp_path),
        ),
        encoding="utf-8",
    )
    res_fail = subprocess.run(
        [sys.executable, str(script_fail)], check=False, capture_output=True, text=True
    )
    assert res_fail.returncode == 37
    assert (run_fail / "train.exitcode").read_text(encoding="utf-8").strip() == "37"
    fail_exit = json.loads((run_fail / "run_exit.json").read_text(encoding="utf-8"))
    assert fail_exit["exit_code"] == 37
    assert fail_exit["run_name"] == "v722_fail_case"
    assert fail_exit["stage"] == "eval"

    # Case 2: crash during Popen (missing binary) still triggers try/finally lifecycle files
    run_crash = tmp_path / "run_crash"
    run_crash.mkdir(parents=True)
    (run_crash / "train.exitcode").write_text("0\n", encoding="utf-8")
    script_crash = tmp_path / "runner_crash.py"
    script_crash.write_text(
        launcher.render_remote_runner_script(
            run_name="v722_crash_case",
            stage="zero_rl_s2",
            run_dir=str(run_crash),
            cmd=["/nonexistent_hydra3_binary_should_crash"],
            xla_cache_dir=str(tmp_path / "xla_cache_v721"),
            git_sha=live_sha,
            work_dir=str(tmp_path),
        ),
        encoding="utf-8",
    )
    res_crash = subprocess.run(
        [sys.executable, str(script_crash)], check=False, capture_output=True, text=True
    )
    assert res_crash.returncode == 1
    assert (run_crash / "train.exitcode").read_text(encoding="utf-8").strip() == "1"
    crash_exit = json.loads((run_crash / "run_exit.json").read_text(encoding="utf-8"))
    assert crash_exit["exit_code"] == 1
    assert "FileNotFoundError" in crash_exit["error"]
    assert (run_crash / "run_manifest.json").exists()


def test_render_runner_enforces_save_every_on_raw_training_cmd() -> None:
    raw_cmd = [
        "python3",
        "/content/hydra3/hydra3_tpu/scripts/train_tpu_v72.py",
        "--save-every",
        "320",
    ]
    with pytest.raises(ValueError, match="Refusing --save-every 320 > 160"):
        launcher.render_remote_runner_script(
            run_name="v722_bad_save",
            stage="zero_rl_s2",
            run_dir="/content/runs/v722_bad_save",
            cmd=raw_cmd,
            repo_root=REPO_ROOT,
        )


def test_upload_files_invokes_colab_upload_and_rejects_bad_paths(tmp_path: Path) -> None:
    src_a = tmp_path / "hydra3_tpu" / "scripts" / "eval_search_tpu.py"
    src_b = tmp_path / "mahcu" / "include" / "mahcu" / "token_wire.hpp"
    src_a.parent.mkdir(parents=True)
    src_b.parent.mkdir(parents=True)
    src_a.write_text("# eval\n", encoding="utf-8")
    src_b.write_text("// wire\n", encoding="utf-8")

    calls: list[list[str]] = []

    def _fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    pairs = launcher.upload_files(
        "v6e-live",
        tmp_path,
        [
            "hydra3_tpu/scripts/eval_search_tpu.py",
            "mahcu/include/mahcu/token_wire.hpp",
        ],
        remote_repo="/content/hydra3",
        runner=_fake_runner,
    )
    assert pairs == [
        (str(src_a), "/content/hydra3/hydra3_tpu/scripts/eval_search_tpu.py"),
        (str(src_b), "/content/hydra3/mahcu/include/mahcu/token_wire.hpp"),
    ]
    assert calls == [
        [
            "colab",
            "upload",
            "-s",
            "v6e-live",
            str(src_a),
            "/content/hydra3/hydra3_tpu/scripts/eval_search_tpu.py",
        ],
        [
            "colab",
            "upload",
            "-s",
            "v6e-live",
            str(src_b),
            "/content/hydra3/mahcu/include/mahcu/token_wire.hpp",
        ],
    ]

    with pytest.raises(ValueError, match="escapes repo_root"):
        launcher.upload_files("v6e-live", tmp_path, ["../outside.py"], runner=_fake_runner)

    with pytest.raises(FileNotFoundError):
        launcher.upload_files("v6e-live", tmp_path, ["does_not_exist.py"], runner=_fake_runner)


def test_rebuild_cpp_snippet_parses_and_includes_targets() -> None:
    snippet = launcher.rebuild_cpp_snippet(
        remote_repo="/content/hydra3",
        build_dir="/content/build_mahcu_tpu",
        targets=("_mahcu_tpu_ext", "test_belief_search_host"),
        smoke_tests=("test_belief_search_host",),
        configure=True,
        git_sha="beeca3d4",
    )
    ast.parse(snippet)
    assert "_mahcu_tpu_ext" in snippet
    assert "test_belief_search_host" in snippet
    assert "cmake" in snippet
    assert "beeca3d4" in snippet


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["git-sha"]) == 0
    assert capsys.readouterr().out.strip() == launcher.resolve_local_git_sha(REPO_ROOT)

    train_out = tmp_path / "train_runner.py"
    with pytest.raises(ValueError, match="Refusing --save-every 320 > 160"):
        launcher.main(
            [
                "train",
                "--run-name",
                "v722_cli_bad",
                "--save-every",
                "320",
                "--script-out",
                str(train_out),
            ]
        )

    assert (
        launcher.main(
            [
                "train",
                "--run-name",
                "v722_cli_ok",
                "--save-every",
                "160",
                "--explain-cache-misses",
                "--script-out",
                str(train_out),
            ]
        )
        == 0
    )
    train_src = train_out.read_text(encoding="utf-8")
    ast.parse(train_src)
    assert "/content/xla_cache_v721" in train_src
    assert "'JAX_EXPLAIN_CACHE_MISSES': '1'" in train_src

    eval_out = tmp_path / "eval_runner.py"
    assert (
        launcher.main(
            [
                "eval-search",
                "--run-name",
                "v722_eval_ok",
                "--cand-ckpt",
                "/content/runs/s2c/actor.eval_ema.safetensors",
                "--script-out",
                str(eval_out),
            ]
        )
        == 0
    )
    eval_src = eval_out.read_text(encoding="utf-8")
    ast.parse(eval_src)
    assert "--clearml-log" in eval_src


def test_watchdog_and_tailer_parse_generated_lifecycle_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "v722_compat_check"
    script_path = tmp_path / "runner_compat.py"
    script_path.write_text(
        launcher.render_remote_runner_script(
            run_name="v722_compat_check",
            stage="zero_rl_s2",
            run_dir=str(run_dir),
            cmd=[sys.executable, "-c", "print('ok')"],
            xla_cache_dir=str(tmp_path / "xla_cache_v721"),
            repo_root=REPO_ROOT,
            work_dir=str(tmp_path),
        ),
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, str(script_path)], check=False, capture_output=True, text=True
    )
    assert res.returncode == 0

    infra_dir = REPO_ROOT / "v7" / "v7.2" / "infra"
    if str(infra_dir) not in sys.path:
        sys.path.insert(0, str(infra_dir))
    clearml_v72_tailer = _load_module("clearml_v72_tailer", infra_dir / "clearml_v72_tailer.py")
    fleet_red_watchdog = _load_module("fleet_red_watchdog", infra_dir / "fleet_red_watchdog.py")

    assert fleet_red_watchdog._infer_run_fleet(run_dir, run_dir.name) == "colab_tpu_v6e"
    assert fleet_red_watchdog._infer_stage(run_dir) == "zero_rl_s2"
    pause_reason = clearml_v72_tailer._stall_clock_pause_reason(
        run_dir, run_dir / "metrics.jsonl", "colab_tpu_v6e"
    )
    assert pause_reason == "run_exit_finished"


def test_colab_exec_script_and_detach_snippet(tmp_path: Path) -> None:
    seen: list[list[str]] = []
    captured_body: list[str] = []

    def _fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        f_idx = cmd.index("-f")
        captured_body.append(Path(cmd[f_idx + 1]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="OK\n", stderr="")

    detach_code = launcher.render_detach_bootstrap_snippet(
        remote_script_path="/content/runs/v722_s2/run_launcher.py",
        script_text="print('hello')\n",
        launcher_log_path="/content/runs/v722_s2/launcher_bootstrap.log",
    )
    ast.parse(detach_code)
    assert "start_new_session=True" in detach_code

    out = launcher.colab_exec_script(
        "v6e-live",
        detach_code,
        timeout=120,
        lock_file=tmp_path / "colab.lock",
        runner=_fake_runner,
    )
    assert out == "OK\n"
    assert len(seen) == 1
    assert seen[0][:6] == [
        "flock",
        str(tmp_path / "colab.lock"),
        "colab",
        "exec",
        "-s",
        "v6e-live",
    ]
    assert captured_body == [detach_code]
    tmp_script = Path(seen[0][seen[0].index("-f") + 1])
    assert not tmp_script.exists()
