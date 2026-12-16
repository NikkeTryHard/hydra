"""Inline audit runner, rewind-safe JSONL log consumer, and live `tail` command."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

import audit_v71

from . import lifecycle
from .charts_diag import (
    _report_attnres_diag_event,
    _report_fp8_diag_event,
    _report_g1_diag_event,
    _report_pfsp_table_event,
    _report_probe_diag_event,
    _report_weight_diag_event,
)
from .charts_eval_bc import (
    _report_bc_chunk_event,
    _report_bc_done_event,
    _report_eval_event,
    _report_val_bc_event,
)
from .charts_ppo import (
    _report_bc_ddp_init_event,
    _report_perf_event,
    _report_ppo_gen_event,
)
from .lifecycle import (
    DEFAULT_PROJECTS,
    _as_int,
    _handle_sig,
    _load_json_file,
    _load_state,
    _open_or_resume_task,
    _parse_tags,
    _record_phase_start,
    _report_auto_extras,
    _save_state,
)
from .telemetry import (
    _poll_system_metrics,
    _report_checkpoint_synced_event,
    _report_cluster_gpu_stats_event,
    _report_g4_gpu_stats_event,
    _report_mortal_v4_eval_event,
)


def _run_inline_audit(
    task: Any,
    log_path: Path,
    state: dict[str, Any],
    *,
    repo_dir: Path,
    manifest: dict[str, Any] | None,
    upload_summary: bool = False,
) -> dict[str, Any] | None:
    if not log_path.exists():
        return None
    res = audit_v71.evaluate_log(
        log_path, check_liveness=False, repo_dir=repo_dir, manifest=manifest
    )
    cur_iter = int(state.get("current_iter") or 0)
    logger = task.get_logger()
    logger.report_scalar("Audit/RedCount", "count", float(res["red_count"]), iteration=cur_iter)
    logger.report_scalar(
        "Audit/YellowCount", "count", float(res["yellow_count"]), iteration=cur_iter
    )

    sig = json.dumps({"r": res["red"], "y": res["yellow"]}, sort_keys=True)
    if sig != state.get("last_audit_sig"):
        state["last_audit_sig"] = sig
        level = 40 if res["red_count"] > 0 else (30 if res["yellow_count"] > 0 else 20)
        logger.report_text(
            f"[AUDIT iter={cur_iter} verdict={res['verdict']}] "
            f"RED({res['red_count']}): {', '.join(res['red']) or 'none'} | "
            f"YELLOW({res['yellow_count']}): {', '.join(res['yellow']) or 'none'}",
            level=level,
            print_console=False,
        )
    if upload_summary:
        with contextlib.suppress(Exception):
            task.upload_artifact(name="audit_v71_summary", artifact_object=res)
    return res


def _consume_log(
    task: Any,
    log_path: Path,
    state: dict[str, Any],
    *,
    diff_file: Path | None,
    manifest: dict[str, Any] | None,
    repo_dir: Path,
    entry_point: str,
) -> bool:
    if not log_path.exists():
        return False
    offset = int(state.get("byte_offset") or 0)
    fsize = log_path.stat().st_size
    if fsize < offset:
        offset = 0
    if fsize <= offset:
        return False

    dirty = False
    with log_path.open("rb") as fh:
        fh.seek(offset)
        while not lifecycle._STOP:
            line_start = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                offset = line_start
                break
            offset = fh.tell()
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            ev = rec.get("event")
            if ev in ("ppo_start", "bc_start"):
                dirty |= _record_phase_start(
                    task,
                    str(ev),
                    rec,
                    state,
                    diff_file=diff_file,
                    manifest=manifest,
                    repo_dir=repo_dir,
                    entry_point=entry_point,
                )
            elif ev == "bc_chunk":
                dirty |= _report_bc_chunk_event(task, rec, state)
            elif ev in ("bc_val", "bc_eval"):
                dirty |= _report_val_bc_event(task, rec, state, is_bc=True)
            elif ev == "bc_done" or (
                ev is None
                and "checkpoint" in rec
                and "ce_loss" in rec
                and "decisions" in rec
                and "generation" not in rec
            ):
                dirty |= _report_bc_done_event(task, rec, state)
            elif ev in (
                "ppo_eval_anchor",
                "ppo_anchor_eval",
                "ppo_eval_audit",
                "ppo_eval_prev_best",
                "ppo_eval_holdout",
                "ppo_eval",
                "eval_v71",
                "gauntlet_result",
            ):
                dirty |= _report_eval_event(task, rec, state)
            elif ev == "ppo_val_bc":
                dirty |= _report_val_bc_event(task, rec, state, is_bc=False)
            elif ev == "ppo_weight_diag":
                dirty |= _report_weight_diag_event(task, rec, state)
            elif ev == "ppo_fp8_diag":
                dirty |= _report_fp8_diag_event(task, rec, state)
            elif ev == "ppo_probe_diag":
                dirty |= _report_probe_diag_event(task, rec, state)
            elif ev == "ppo_g1_diag":
                dirty |= _report_g1_diag_event(task, rec, state)
            elif ev == "ppo_attnres_diag":
                dirty |= _report_attnres_diag_event(task, rec, state)
            elif ev == "ppo_pfsp_table":
                dirty |= _report_pfsp_table_event(task, rec, state)
            elif ev == "perf_result":
                dirty |= _report_perf_event(task, rec, state)
            elif ev == "bc_ddp_init":
                dirty |= _report_bc_ddp_init_event(task, rec, state)
            elif ev == "cluster_gpu_stats":
                dirty |= _report_cluster_gpu_stats_event(task, rec, state)
            elif ev == "g4_gpu_stats":
                dirty |= _report_g4_gpu_stats_event(task, rec, state)
            elif ev == "checkpoint_synced":
                dirty |= _report_checkpoint_synced_event(task, rec, state)
            elif ev == "mortal_v4_eval":
                dirty |= _report_mortal_v4_eval_event(task, rec, state)
            elif ev == "ppo_gen" or (ev is None and "generation" in rec and "decisions" in rec):
                dirty |= _report_ppo_gen_event(task, rec, state)
            elif isinstance(ev, str) and ev:
                # Unknown structured event -> auto-discover all finite numeric scalars.
                step = (
                    _as_int(rec.get("generation"))
                    or _as_int(rec.get("opt_step"))
                    or int(state.get("current_iter") or 0)
                )
                _report_auto_extras(task.get_logger(), ev, rec, set(), step)
                dirty = True

    state["byte_offset"] = offset
    return dirty


def _cmd_tail(args: argparse.Namespace) -> int:
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    log_path = Path(args.log_path)
    state_path = (
        Path(args.state_path) if args.state_path else log_path.with_name("clearml_state.json")
    )
    diff_file = Path(args.diff_file) if args.diff_file else None
    manifest = _load_json_file(args.manifest_file)
    repo_dir = Path(args.repo_dir)
    project = args.project or DEFAULT_PROJECTS.get(args.mode, "Hydra3/v7.1-PPO")
    task_name = args.task_name or f"{args.mode}-{log_path.parent.name}"

    state = _load_state(state_path)
    task = _open_or_resume_task(
        project_name=project,
        task_name=task_name,
        task_id=args.task_id,
        tags=_parse_tags(args.tags),
        parent_task_id=args.parent_task_id,
        hypothesis=args.hypothesis,
        repo_dir=repo_dir,
        state=state,
        state_path=state_path,
        task_type="training",
    )
    # Re-install AFTER Task.init() so ClearML SDK's SIGTERM abort hook does not
    # hijack local tailer reloads and mark a live remote cluster run as Aborted.
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    run_start_epoch = float(state.get("run_start_epoch") or time.time())

    try:
        _consume_log(
            task,
            log_path,
            state,
            diff_file=diff_file,
            manifest=manifest,
            repo_dir=repo_dir,
            entry_point=args.entry_point,
        )
        _poll_system_metrics(
            task,
            int(state.get("current_iter") or 0),
            max(0.0, time.time() - run_start_epoch),
            include_local_gpu=not bool(args.no_local_gpu),
        )
        _run_inline_audit(
            task, log_path, state, repo_dir=repo_dir, manifest=manifest, upload_summary=args.once
        )
        _save_state(state_path, state)
        task.flush(wait_for_uploads=True)

        if args.once:
            return 0

        last_sys_poll = time.time()
        last_flush = time.time()
        while not lifecycle._STOP:
            dirty = _consume_log(
                task,
                log_path,
                state,
                diff_file=diff_file,
                manifest=manifest,
                repo_dir=repo_dir,
                entry_point=args.entry_point,
            )
            now = time.time()
            if now - last_sys_poll >= args.sys_poll_secs:
                _poll_system_metrics(
                    task,
                    int(state.get("current_iter") or 0),
                    max(0.0, now - run_start_epoch),
                    include_local_gpu=not bool(args.no_local_gpu),
                )
                last_sys_poll = now
            if dirty:
                _run_inline_audit(
                    task,
                    log_path,
                    state,
                    repo_dir=repo_dir,
                    manifest=manifest,
                    upload_summary=False,
                )
            if dirty or (now - last_flush >= args.flush_secs):
                _save_state(state_path, state)
                task.flush(wait_for_uploads=False)
                last_flush = now
            time.sleep(args.poll_secs)
    finally:
        with contextlib.suppress(Exception):
            _consume_log(
                task,
                log_path,
                state,
                diff_file=diff_file,
                manifest=manifest,
                repo_dir=repo_dir,
                entry_point=args.entry_point,
            )
            _run_inline_audit(
                task, log_path, state, repo_dir=repo_dir, manifest=manifest, upload_summary=True
            )
            _save_state(state_path, state)
            task.flush(wait_for_uploads=True)
            if args.once:
                task.close()

    if not args.once and lifecycle._STOP:
        # Leave ClearML task status in_progress across local tailer reloads.
        os._exit(0)
    return 0
