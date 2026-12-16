#!/usr/bin/env python3
"""Event-driven local-mirror stage completion watcher for ACES training runs.

Watches the locally mirrored `metrics.jsonl` and `cluster_telemetry.jsonl` (populated
by `remote_clearml_bridge.py`) and exits cleanly with JSON status as soon as either:
  - A `bc_done` / `ppo_done` event is observed at or past `--target-step` / `--target-gen`,
  - `opt_step >= --target-step` (BC) or `generation >= --target-gen` (PPO) is reached AND
    the remote `train.pid` exits (`pid_alive == 0`) or a `bc_done`/`ppo_done` record appears, OR
  - Unexpected crash/stop (`pid_alive == 0` for 3 consecutive telemetry samples while below target).

Zero SSH load (reads local mirrored files only).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def _scan_progress(path: Path, mode: str) -> tuple[int, list[dict[str, Any]]]:
    """Scan full metrics.jsonl for latest progress & done events (immune to 15s telemetry noise)."""
    cur = 0
    done_evs: list[dict[str, Any]] = []
    if not path.exists():
        return cur, done_evs
    target_ev = "bc_chunk" if mode == "bc" else "ppo_gen"
    done_ev = "bc_done" if mode == "bc" else "ppo_done"
    key = "opt_step" if mode == "bc" else "generation"
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if target_ev not in ln and done_ev not in ln:
                continue
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict):
                continue
            ev = d.get("event")
            if ev == target_ev:
                v = d.get(key)
                if isinstance(v, (int, float)):
                    cur = int(v)
            elif ev == done_ev:
                done_evs.append(d)
    return cur, done_evs


def main() -> int:
    ap = argparse.ArgumentParser(description="Watch mirrored ACES stage completion.")
    ap.add_argument("--root", required=True, help="Local mirrored run root (contains logs/)")
    ap.add_argument("--mode", choices=("bc", "ppo"), default="bc")
    ap.add_argument(
        "--target-step", type=int, default=0, help="Target BC opt_step (e.g. 586100 or 761100)"
    )
    ap.add_argument("--target-gen", type=int, default=0, help="Target PPO generation")
    ap.add_argument("--poll-secs", type=float, default=15.0)
    args = ap.parse_args()

    log_dir = Path(args.root) / "logs"
    metrics_p = log_dir / "metrics.jsonl"
    telem_p = log_dir / "cluster_telemetry.jsonl"
    start_ts = time.time()
    dead_streak = 0
    seen_alive = False

    while True:
        cur_prog, done_evs = _scan_progress(metrics_p, args.mode)
        telem: list[dict[str, Any]] = []
        if telem_p.exists():
            for ln in telem_p.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]:
                ln = ln.strip()
                if ln.startswith("{"):
                    try:
                        d = json.loads(ln)
                        if isinstance(d, dict):
                            telem.append(d)
                    except json.JSONDecodeError:
                        pass
        last_t = telem[-1] if telem else {}
        pid_alive = int(last_t.get("pid_alive") or 0) if last_t else 1
        t_ts = float(last_t.get("ts_unix") or 0.0) if last_t else 0.0
        now_ts = time.time()
        telem_stale = bool(seen_alive and t_ts > 0.0 and (now_ts - t_ts) > 300.0)
        if t_ts >= start_ts - 30.0:
            if pid_alive == 1 and not telem_stale:
                seen_alive = True
                dead_streak = 0
            elif seen_alive:
                dead_streak += 1

        if args.mode == "bc":
            cur_step = cur_prog
            for d in reversed(done_evs):
                d_step = int(d.get("opt_step") or cur_step)
                if args.target_step <= 0 or d_step >= args.target_step:
                    print(
                        json.dumps(
                            {
                                "status": "STAGE_COMPLETE",
                                "mode": "bc",
                                "opt_step": d_step,
                                "target_step": args.target_step,
                                "done_event": d,
                            },
                            indent=2,
                        ),
                        flush=True,
                    )
                    return 0
            if args.target_step > 0 and cur_step >= args.target_step and dead_streak >= 2:
                print(
                    json.dumps(
                        {
                            "status": "STAGE_COMPLETE_BY_STEP",
                            "mode": "bc",
                            "opt_step": cur_step,
                            "target_step": args.target_step,
                        },
                        indent=2,
                    ),
                    flush=True,
                )
                return 0
            if seen_alive and dead_streak >= 4:
                print(
                    json.dumps(
                        {
                            "status": "UNEXPECTED_PROCESS_EXIT",
                            "mode": "bc",
                            "opt_step": cur_step,
                            "target_step": args.target_step,
                            "telem_stale": telem_stale,
                            "last_telem": last_t,
                        },
                        indent=2,
                    ),
                    flush=True,
                )
                return 3
        else:
            cur_gen = cur_prog
            for d in reversed(done_evs):
                d_gen = int(d.get("generation") or cur_gen)
                if args.target_gen <= 0 or d_gen >= args.target_gen:
                    print(
                        json.dumps(
                            {
                                "status": "STAGE_COMPLETE",
                                "mode": "ppo",
                                "generation": d_gen,
                                "target_gen": args.target_gen,
                                "done_event": d,
                            },
                            indent=2,
                        ),
                        flush=True,
                    )
                    return 0
            if args.target_gen > 0 and cur_gen >= args.target_gen and dead_streak >= 2:
                print(
                    json.dumps(
                        {
                            "status": "STAGE_COMPLETE",
                            "mode": "ppo",
                            "generation": cur_gen,
                            "target_gen": args.target_gen,
                        },
                        indent=2,
                    ),
                    flush=True,
                )
                return 0
            if seen_alive and dead_streak >= 4:
                print(
                    json.dumps(
                        {
                            "status": "UNEXPECTED_PROCESS_EXIT",
                            "mode": "ppo",
                            "generation": cur_gen,
                            "target_gen": args.target_gen,
                            "telem_stale": telem_stale,
                            "last_telem": last_t,
                        },
                        indent=2,
                    ),
                    flush=True,
                )
                return 3

        time.sleep(max(5.0, args.poll_secs))


if __name__ == "__main__":
    raise SystemExit(main())
