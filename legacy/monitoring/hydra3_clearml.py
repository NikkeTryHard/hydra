#!/usr/bin/env python3
"""Unified ClearML-to-the-Max logger for Hydra3 v7.1 (BC, PPO, Gauntlet, Perf, Gates).

Fixes every forensic flaw found in the legacy Stage 2 bridge:
  1. Zero X-axis corruption (`reuse_last_task_id=tid, continue_last_task=0`,
     immediate `task.set_initial_iteration(0)`, `System/GPU` indexed by
     `current_step_or_gen`, `elapsed_s` logged as a Y-axis scalar on `System/Runtime`).
  2. Cryptographic git/binary/diff provenance via `Task.set_script(...)` plus
     stale-binary HEAD mismatch detection.
  3. Append-only multi-phase retune tracking (`state["phases"]`) with per-phase
     immutable configurations and explicit hyperparameter diffs.
  4. Full experiment lineage (`parent_clearml_task_id`, `hypothesis`, tags,
     user properties).
  5. Tier/opponent-scoped dynamic chart titles (zero hardcoded `(1024g)`),
     exhaustive handling of all BC/PPO/v7.1 events, tables, matrices, artifacts,
     and automatic discovery of unknown numeric scalars under `Extra/<event>/<key>`.
  6. Inline non-lying audit via `audit_v71.evaluate_log(...)`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if "CLEARML_CONFIG_FILE" not in os.environ:
    _default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
    if _default_conf.exists():
        os.environ["CLEARML_CONFIG_FILE"] = str(_default_conf)

SCRIPT_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = SCRIPT_DIR.parent.parent / "scripts"
for _p in (str(SCRIPT_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit_v71  # noqa: E402
from _clearml import (  # noqa: E402
    _JSON_IO_ERRS,
    _NUM_ERRS,
    _STOP,
    _SUBPROC_ERRS,
    _TASK_LOOKUP_ERRS,
    DEFAULT_PROJECTS,
    DEFAULT_REPO_DIR,
    METADATA_SKIP_KEYS,
    VOLATILE_PHASE_KEYS,
    _add_common_args,
    _apply_provenance,
    _as_flag,
    _as_float,
    _as_int,
    _cmd_log_gate,
    _cmd_log_gauntlet,
    _cmd_log_perf,
    _cmd_tail,
    _consume_log,
    _default_state,
    _eval_title_for,
    _event_dedup_check,
    _handle_sig,
    _load_json_file,
    _load_state,
    _open_or_resume_task,
    _parse_tags,
    _poll_system_metrics,
    _record_phase_start,
    _report_attnres_diag_event,
    _report_auto_extras,
    _report_bc_chunk_event,
    _report_bc_ddp_init_event,
    _report_bc_done_event,
    _report_checkpoint_synced_event,
    _report_cluster_gpu_stats_event,
    _report_eval_event,
    _report_fp8_diag_event,
    _report_fp8_dict,
    _report_g1_diag_event,
    _report_g4_gpu_stats_event,
    _report_matrix_safe,
    _report_mortal_v4_eval_event,
    _report_perf_event,
    _report_pfsp_table_event,
    _report_ppo_gen_event,
    _report_probe_diag_event,
    _report_val_bc_event,
    _report_weight_diag_event,
    _run_cmd,
    _run_inline_audit,
    _safe_set_script,
    _save_state,
    _sha256_bytes,
    _sha256_json,
    build_parser,
    main,
)

__all__ = [
    "DEFAULT_PROJECTS",
    "DEFAULT_REPO_DIR",
    "METADATA_SKIP_KEYS",
    "SCRIPT_DIR",
    "VOLATILE_PHASE_KEYS",
    "_JSON_IO_ERRS",
    "_NUM_ERRS",
    "_STOP",
    "_SUBPROC_ERRS",
    "_TASK_LOOKUP_ERRS",
    "_add_common_args",
    "_apply_provenance",
    "_as_flag",
    "_as_float",
    "_as_int",
    "_cmd_log_gate",
    "_cmd_log_gauntlet",
    "_cmd_log_perf",
    "_cmd_tail",
    "_consume_log",
    "_default_state",
    "_eval_title_for",
    "_event_dedup_check",
    "_handle_sig",
    "_load_json_file",
    "_load_state",
    "_open_or_resume_task",
    "_parse_tags",
    "_poll_system_metrics",
    "_record_phase_start",
    "_report_attnres_diag_event",
    "_report_auto_extras",
    "_report_bc_chunk_event",
    "_report_bc_ddp_init_event",
    "_report_bc_done_event",
    "_report_checkpoint_synced_event",
    "_report_cluster_gpu_stats_event",
    "_report_eval_event",
    "_report_fp8_diag_event",
    "_report_fp8_dict",
    "_report_g1_diag_event",
    "_report_g4_gpu_stats_event",
    "_report_matrix_safe",
    "_report_mortal_v4_eval_event",
    "_report_perf_event",
    "_report_pfsp_table_event",
    "_report_ppo_gen_event",
    "_report_probe_diag_event",
    "_report_val_bc_event",
    "_report_weight_diag_event",
    "_run_cmd",
    "_run_inline_audit",
    "_safe_set_script",
    "_save_state",
    "_sha256_bytes",
    "_sha256_json",
    "audit_v71",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
