#!/usr/bin/env python3
"""Sync a NCSA DeltaAI GH200 Hydra3 v7.2 run directory locally and upload verbosely to ClearML.

Pulls `metrics.jsonl`, `alerts.jsonl`, `sys_health.jsonl`, `run_manifest.json`, `run_exit.json`,
`train.log`, `eval.log`, and `evals/*.json` (excluding multi-GB `.safetensors` weights unless
`--include-weights` is passed) from DeltaAI `/work/nvme/bgsf/skaneko1/hydra3_v72/runs/<remote>`
into `v7/v7.2/runs/deltaai_gh200/<local_name>/`, then invokes `clearml_v72_tailer.py` once to
upload EVERY metric, alert graph, verbatim console log, hyperparameter, environment property,
artifact, and maximally verbose Markdown description to the local ClearML server.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _read_run_exit(path: Path) -> tuple[int | None, bool, str]:
    """Return (exit_code, preempted, signature) parsed from run_exit.json."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None, False, ""
    if not isinstance(doc, dict):
        return None, False, ""
    exit_code: int | None = None
    if doc.get("exit_code") is not None:
        try:
            exit_code = int(doc["exit_code"])
        except (TypeError, ValueError):
            exit_code = None
    preempted = bool(doc.get("preempted", False))
    sig = f"{doc.get('finished_iso', '')}:{doc.get('finished_ts', '')}:{exit_code}:{preempted}"
    return exit_code, preempted, sig


def _is_clean_preemption(exit_code: int | None, preempted: bool) -> bool:
    return preempted and exit_code in (0, 75)


def _is_run_exit_superseded(re_path: Path, grace_s: float = 15.0) -> bool:
    """Return True when run_exit.json predates a resumed run's metrics.jsonl or launcher run_manifest.json."""
    try:
        re_mtime = float(re_path.stat().st_mtime)
    except OSError:
        return False
    run_dir = re_path.parent
    metrics_p = run_dir / "metrics.jsonl"
    try:
        if metrics_p.exists() and float(metrics_p.stat().st_mtime) > re_mtime + grace_s:
            return True
    except OSError:
        pass
    manifest_p = run_dir / "run_manifest.json"
    try:
        if manifest_p.exists() and float(manifest_p.stat().st_mtime) > re_mtime + grace_s:
            try:
                mdoc = json.loads(manifest_p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(mdoc, dict) and bool(mdoc.get("synthesized_by_tailer", False)):
                    return False
            except (OSError, json.JSONDecodeError, ValueError):
                pass
            return True
    except OSError:
        pass
    return False


def _check_final_run_exit(re_path: Path) -> tuple[bool, int | None]:
    """Return (is_final_exit, exit_code), ignoring corrupt/partial, clean-preemption, or superseded files."""
    if not re_path.exists():
        return False, None
    if _is_run_exit_superseded(re_path):
        return False, None
    re_exit_code, re_preempted, _ = _read_run_exit(re_path)
    if re_exit_code is None or _is_clean_preemption(re_exit_code, re_preempted):
        return False, None
    return True, re_exit_code


def _rsync_once(remote_host: str, remote_dir: str, local_dir: Path, include_weights: bool) -> bool:
    rsync_cmd = [
        "rsync",
        "-az",
        "--partial",
        "--delay-updates",
        "--exclude=*.nsys-rep",
        "--exclude=*.sqlite",
    ]
    if not include_weights:
        rsync_cmd.append("--exclude=*.safetensors")
    rsync_cmd.extend([f"{remote_host}:{remote_dir.rstrip('/')}/", f"{local_dir}/"])
    res = subprocess.run(rsync_cmd, check=False)
    return res.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync DeltaAI GH200 run and log verbosely to ClearML")
    ap.add_argument("--remote-host", default="deltaai")
    ap.add_argument(
        "--remote-dir",
        required=True,
        help="Remote directory on DeltaAI (e.g. /work/nvme/bgsf/skaneko1/hydra3_v72/runs/exp1)",
    )
    ap.add_argument("--local-dir", required=True, help="Local mirror directory under v7/v7.2/runs/")
    ap.add_argument("--project", default="Hydra3/v7.2")
    ap.add_argument("--name", required=True, help="ClearML task name")
    ap.add_argument("--stage", default="zero_rl_s2", help="v7.2 stage name for tailer")
    ap.add_argument("--tags", default="v7.2,deltaai,gh200,sm90a,pure_zero_rl,riichidev")
    ap.add_argument("--description", required=True, help="Maximally verbose Markdown description")
    ap.add_argument("--baseline-eval-dir", default="", help="Optional local baseline eval dir")
    ap.add_argument("--reuse-task-id", default="", help="Optional existing ClearML task id")
    ap.add_argument("--include-weights", action="store_true", help="Also rsync *.safetensors")
    ap.add_argument(
        "--skip-rsync",
        action="store_true",
        help="Skip initial rsync when local_dir was just mirrored by cloud_sync_bridge.py",
    )
    ap.add_argument(
        "--follow",
        action="store_true",
        help="Mirror continuously every --sync-interval seconds and stream live to ClearML until run_exit.json appears or SIGTERM",
    )
    ap.add_argument("--sync-interval", type=float, default=60.0, help="Seconds between live rsyncs")
    ap.add_argument(
        "--clearml-python",
        default=str(Path.home() / "tmp" / "clearml-venv" / "bin" / "python"),
    )
    args = ap.parse_args()

    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "evals").mkdir(parents=True, exist_ok=True)

    lock_path = local_dir / ".clearml_sync.lock"
    lock_fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fh.close()
        print(
            f"[sync-deltaai] another sync already active for {local_dir}; skipping",
            flush=True,
        )
        return 0

    try:
        return _run_sync(args, local_dir)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def _run_sync(args: argparse.Namespace, local_dir: Path) -> int:
    if not args.skip_rsync:
        print(
            f"[sync-deltaai] initial rsync {args.remote_host}:{args.remote_dir} -> {local_dir}",
            flush=True,
        )
        init_ok = _rsync_once(args.remote_host, args.remote_dir, local_dir, args.include_weights)
        if not init_ok:
            print(
                f"[sync-deltaai] ERROR: initial rsync failed for {args.remote_host}:{args.remote_dir}",
                file=sys.stderr,
                flush=True,
            )
            if not args.follow:
                return 1

    hw_label = "NCSA DeltaAI NVIDIA GH200 120GB (sm_90a, Grace aarch64)"
    manifest_path = local_dir / "run_manifest.json"
    cfg_dict: dict[str, object] = {
        "remote_host": args.remote_host,
        "remote_dir": args.remote_dir,
        "local_mirror": str(local_dir),
        "hardware": hw_label,
    }
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(m, dict):
                cfg_dict["manifest"] = m
                if isinstance(m.get("hardware"), str) and m["hardware"].strip():
                    hw_label = m["hardware"].strip()
                    cfg_dict["hardware"] = hw_label
        except (OSError, json.JSONDecodeError):
            pass

    repo_root = Path(__file__).resolve().parent.parent
    tailer = repo_root / "v7" / "v7.2" / "infra" / "clearml_v72_tailer.py"
    env = dict(os.environ)
    env.setdefault(
        "CLEARML_CONFIG_FILE", str(Path.home() / "tmp" / "clearml-server" / "client.conf")
    )

    cmd = [
        args.clearml_python,
        str(tailer),
        "--project",
        args.project,
        "--name",
        args.name,
        "--stage",
        args.stage,
        "--metrics",
        str(local_dir / "metrics.jsonl"),
        "--eval-dir",
        str(local_dir / "evals"),
        "--alerts-out",
        str(local_dir / "alerts_synced.jsonl"),
        "--train-log",
        str(local_dir / "train.log"),
        "--eval-log",
        str(local_dir / "eval.log"),
        "--exit-code-file",
        str(local_dir / "train.exitcode"),
        "--no-local-gpu",
        "--hardware-label",
        hw_label,
        "--tags",
        args.tags,
        "--config-json",
        json.dumps(cfg_dict),
        "--description",
        args.description,
    ]
    if args.baseline_eval_dir:
        cmd.extend(["--baseline-eval-dir", args.baseline_eval_dir])
    reuse_tid = str(args.reuse_task_id or "").strip()
    if not reuse_tid:
        tid_file = local_dir / "clearml_task_id.txt"
        if tid_file.exists():
            try:
                reuse_tid = tid_file.read_text(encoding="utf-8").strip()
            except OSError:
                reuse_tid = ""
    if reuse_tid:
        cmd.extend(["--reuse-task-id", reuse_tid])

    if not args.follow:
        cmd.append("--once")
        print(f"[sync-deltaai] uploading verbosely to ClearML ({args.name})...", flush=True)
        subprocess.run(cmd, env=env, check=True)
        return 0

    cmd.extend(["--watch-pid", str(os.getpid())])

    stop = False

    def _on_sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    exit_rc = 0
    seen_preempt_sig = ""
    tailer_proc = subprocess.Popen(cmd, env=env)
    try:
        while not stop:
            time.sleep(max(5.0, args.sync_interval))
            if not args.skip_rsync and not _rsync_once(
                args.remote_host, args.remote_dir, local_dir, args.include_weights
            ):
                print(
                    f"[sync-deltaai] warning: periodic rsync failed for "
                    f"{args.remote_host}:{args.remote_dir}; will retry",
                    file=sys.stderr,
                    flush=True,
                )
            re_path = local_dir / "run_exit.json"
            if re_path.exists() and not _is_run_exit_superseded(re_path):
                re_exit_code, re_preempted, re_sig = _read_run_exit(re_path)
                if re_exit_code is None:
                    print(
                        "[sync-deltaai] warning: corrupt/partial run_exit.json; keeping follow active...",
                        file=sys.stderr,
                        flush=True,
                    )
                elif _is_clean_preemption(re_exit_code, re_preempted):
                    if re_sig != seen_preempt_sig:
                        seen_preempt_sig = re_sig
                        print(
                            f"[sync-deltaai] detected clean preemption run_exit.json "
                            f"(exit_code={re_exit_code}); keeping follow active for resumed job...",
                            flush=True,
                        )
                else:
                    is_final, _ = _check_final_run_exit(re_path)
                    if is_final:
                        print(
                            "[sync-deltaai] detected run_exit.json; performing final sync...",
                            flush=True,
                        )
                        time.sleep(3.0)
                        if not args.skip_rsync and not _rsync_once(
                            args.remote_host, args.remote_dir, local_dir, args.include_weights
                        ):
                            print(
                                f"[sync-deltaai] warning: final rsync failed for "
                                f"{args.remote_host}:{args.remote_dir}",
                                file=sys.stderr,
                                flush=True,
                            )
                        is_final_post, post_ec = _check_final_run_exit(re_path)
                        if not is_final_post:
                            continue
                        if post_ec is not None and post_ec != 0:
                            exit_rc = post_ec
                        break
            if tailer_proc.poll() is not None:
                if tailer_proc.returncode not in (None, 0):
                    exit_rc = int(tailer_proc.returncode)
                break
    finally:
        time.sleep(4.0)
        if tailer_proc.poll() is None:
            tailer_proc.terminate()
            try:
                tailer_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                tailer_proc.kill()
                tailer_proc.wait(timeout=5)
        tailer_rc = tailer_proc.returncode
        if exit_rc == 0 and tailer_rc is not None and tailer_rc != 0:
            exit_rc = int(tailer_rc)
    return exit_rc


if __name__ == "__main__":
    sys.exit(main())
