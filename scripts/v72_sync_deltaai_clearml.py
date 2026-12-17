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
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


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
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(m, dict):
                cfg_dict["manifest"] = m
                if isinstance(m.get("hardware"), str) and m["hardware"].strip():
                    hw_label = m["hardware"].strip()
                    cfg_dict["hardware"] = hw_label
        except json.JSONDecodeError:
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
    if args.reuse_task_id:
        cmd.extend(["--reuse-task-id", args.reuse_task_id])

    if not args.follow:
        p_dead = subprocess.Popen(["/bin/true"])
        p_dead.wait()
        cmd.extend(["--watch-pid", str(p_dead.pid)])
        print(f"[sync-deltaai] uploading verbosely to ClearML ({args.name})...", flush=True)
        subprocess.run(cmd, env=env, check=True)
        return 0

    stop = False

    def _on_sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    tailer_proc = subprocess.Popen(cmd, env=env)
    try:
        while not stop:
            time.sleep(max(5.0, args.sync_interval))
            if not _rsync_once(args.remote_host, args.remote_dir, local_dir, args.include_weights):
                print(
                    f"[sync-deltaai] warning: periodic rsync failed for "
                    f"{args.remote_host}:{args.remote_dir}; will retry",
                    file=sys.stderr,
                    flush=True,
                )
            if (local_dir / "run_exit.json").exists():
                print("[sync-deltaai] detected run_exit.json; performing final sync...", flush=True)
                time.sleep(3.0)
                if not _rsync_once(
                    args.remote_host, args.remote_dir, local_dir, args.include_weights
                ):
                    print(
                        f"[sync-deltaai] warning: final rsync failed for "
                        f"{args.remote_host}:{args.remote_dir}",
                        file=sys.stderr,
                        flush=True,
                    )
                break
    finally:
        time.sleep(4.0)
        if tailer_proc.poll() is None:
            tailer_proc.terminate()
            try:
                tailer_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                tailer_proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
