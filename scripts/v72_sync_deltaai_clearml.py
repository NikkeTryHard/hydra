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
import subprocess
import sys
from pathlib import Path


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
        "--clearml-python",
        default=str(Path.home() / "tmp" / "clearml-venv" / "bin" / "python"),
    )
    args = ap.parse_args()

    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "evals").mkdir(parents=True, exist_ok=True)

    rsync_cmd = [
        "rsync",
        "-az",
        "--exclude=*.nsys-rep",
        "--exclude=*.sqlite",
    ]
    if not args.include_weights:
        rsync_cmd.append("--exclude=*.safetensors")
    rsync_cmd.extend([f"{args.remote_host}:{args.remote_dir.rstrip('/')}/", f"{local_dir}/"])
    print(f"[sync-deltaai] running: {' '.join(rsync_cmd)}", flush=True)
    subprocess.run(rsync_cmd, check=True)

    manifest_path = local_dir / "run_manifest.json"
    cfg_dict: dict[str, object] = {
        "remote_host": args.remote_host,
        "remote_dir": args.remote_dir,
        "local_mirror": str(local_dir),
        "hardware": "NCSA DeltaAI NVIDIA GH200 120GB (sm_90a, Grace aarch64)",
    }
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(m, dict):
                cfg_dict["manifest"] = m
        except json.JSONDecodeError:
            pass

    repo_root = Path(__file__).resolve().parent.parent
    tailer = repo_root / "v7" / "v7.2" / "infra" / "clearml_v72_tailer.py"
    env = dict(os.environ)
    env.setdefault("CLEARML_CONFIG_FILE", str(Path.home() / "tmp" / "clearml-server" / "client.conf"))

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
        "--tags",
        args.tags,
        "--config-json",
        json.dumps(cfg_dict),
        "--description",
        args.description,
        "--watch-pid",
        "1",  # impossible/parent? No: pass --poll-s 0.1 and use a non-existent pid via wait? Let's pass a dead pid cleanly!
    ]
    # Note: clearml_v72_tailer.py drains all existing lines/logs/evals once and exits cleanly when watch-pid is dead.
    p_dead = subprocess.Popen(["/bin/true"])
    p_dead.wait()
    cmd[-1] = str(p_dead.pid)
    if args.baseline_eval_dir:
        cmd.extend(["--baseline-eval-dir", args.baseline_eval_dir])
    if args.reuse_task_id:
        cmd.extend(["--reuse-task-id", args.reuse_task_id])

    print(f"[sync-deltaai] uploading verbosely to ClearML ({args.name})...", flush=True)
    subprocess.run(cmd, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
