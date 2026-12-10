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

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if "CLEARML_CONFIG_FILE" not in os.environ:
    _default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
    if _default_conf.exists():
        os.environ["CLEARML_CONFIG_FILE"] = str(_default_conf)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_v71  # noqa: E402

DEFAULT_REPO_DIR = Path(os.environ.get("HYDRA3_REPO_DIR", str(Path(__file__).resolve().parents[2])))
DEFAULT_PROJECTS = {
    "bc": "Hydra3/v7.1-BC",
    "ppo": "Hydra3/v7.1-PPO",
    "eval": "Hydra3/v7.1-Gauntlet",
    "auto": "Hydra3/v7.1-PPO",
    "gauntlet": "Hydra3/v7.1-Gauntlet",
    "perf": "Hydra3/v7.1-Perf",
}

METADATA_SKIP_KEYS = frozenset(
    {
        "event",
        "ts_unix",
        "timestamp_ns",
        "generation",
        "done_generations",
        "opt_step",
        "step",
        "chunk",
        "updates",
        "start_gen",
        "start_opt_step",
        "eval_seed",
    }
)

VOLATILE_PHASE_KEYS = frozenset({"ts_unix", "timestamp_ns", "run_id", "phase_idx"})

_STOP = False


def _handle_sig(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


_NUM_ERRS = (TypeError, ValueError)
_SUBPROC_ERRS = (OSError, subprocess.SubprocessError)
_JSON_IO_ERRS = (OSError, json.JSONDecodeError)
_TASK_LOOKUP_ERRS = (ValueError, RuntimeError, OSError)


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except _NUM_ERRS:
        return None
    return fval if math.isfinite(fval) else None


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except _NUM_ERRS:
        return None


def _as_flag(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    return _as_float(val)


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (proc.stdout or proc.stderr).strip()
    except _SUBPROC_ERRS:
        return ""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def _parse_tags(tags_csv: str | None) -> list[str]:
    if not tags_csv:
        return []
    out: list[str] = []
    for part in tags_csv.split(","):
        t = part.strip()
        if t and t not in out:
            out.append(t)
    return out


def _load_json_file(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except _JSON_IO_ERRS:
        return None


def _default_state() -> dict[str, Any]:
    return {
        "task_id": None,
        "byte_offset": 0,
        "run_start_epoch": None,
        "current_iter": 0,
        "phases": [],
        "logged_events": {},
        "bc_anchor_ranks": [],
        "bc_anchor_pt10s": [],
        "bc_anchor_placements": [],
        "bc_anchor_cum_pl": [0, 0, 0, 0],
        "enc_step_sq_sum": 0.0,
        "enc_step_count": 0,
        "league_rk_null": 2.50,
        "opp_greedy": False,
        "last_audit_sig": "",
        "uploaded_artifacts": [],
    }


def _load_state(state_path: Path | None) -> dict[str, Any]:
    state = _default_state()
    if state_path and state_path.exists():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                state.update(data)
        except _JSON_IO_ERRS:
            pass
    return state


def _save_state(state_path: Path | None, state: dict[str, Any]) -> None:
    if not state_path:
        return
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _open_or_resume_task(
    *,
    project_name: str,
    task_name: str,
    task_id: str | None,
    tags: list[str],
    parent_task_id: str | None,
    hypothesis: str | None,
    repo_dir: Path,
    state: dict[str, Any],
    state_path: Path | None,
    task_type: str = "training",
) -> Any:
    """Initialize or resume a ClearML Task with zero X-axis offset corruption."""
    from clearml import Task

    tid = task_id or state.get("task_id")
    if not tid:
        try:
            existing = Task.get_task(project_name=project_name, task_name=task_name)
            if existing is not None:
                tid = existing.id
        except _TASK_LOOKUP_ERRS:
            tid = None

    type_map = {
        "training": Task.TaskTypes.training,
        "testing": Task.TaskTypes.testing,
        "optimizer": Task.TaskTypes.optimizer,
        "custom": Task.TaskTypes.custom,
    }
    ttype = type_map.get(task_type, Task.TaskTypes.training)

    # CRITICAL FIX: NEVER pass continue_last_task=tid! Always use
    # reuse_last_task_id=tid (or False for new), continue_last_task=0,
    # and explicitly reset initial_iteration to 0 immediately.
    init_kwargs: dict[str, Any] = {
        "project_name": project_name,
        "task_name": task_name,
        "task_type": ttype,
        "reuse_last_task_id": tid if tid else False,
        "continue_last_task": 0,
        "auto_connect_arg_parser": False,
        "auto_connect_frameworks": False,
        "auto_resource_monitoring": False,
        "auto_connect_streams": False,
    }
    if tags:
        init_kwargs["tags"] = tags

    task = Task.init(**init_kwargs)
    task.set_initial_iteration(0)

    if tags:
        with contextlib.suppress(Exception):
            task.add_tags(tags)

    lineage = {
        "parent_clearml_task_id": parent_task_id or "",
        "hypothesis": hypothesis or "",
        "repo_dir": str(repo_dir),
    }
    with contextlib.suppress(Exception):
        task.connect(lineage, name="Experiment_Lineage")

    user_props: dict[str, str] = {"repo_dir": str(repo_dir)}
    if parent_task_id:
        user_props["parent_clearml_task_id"] = str(parent_task_id)
        with contextlib.suppress(Exception):
            task.set_parent(str(parent_task_id))
    if hypothesis:
        user_props["hypothesis"] = str(hypothesis)
        with contextlib.suppress(Exception):
            task.set_comment(str(hypothesis))
    if user_props:
        with contextlib.suppress(Exception):
            task.set_user_properties(**user_props)

    state["task_id"] = task.id
    if not state.get("run_start_epoch"):
        state["run_start_epoch"] = time.time()
    _save_state(state_path, state)
    return task


def _safe_set_script(task: Any, **kwargs: Any) -> None:
    """Call Task.set_script cleanly across ClearML versions (2.3.0+ forward-safe)."""
    params = inspect.signature(task.set_script).parameters
    filtered = {k: v for k, v in kwargs.items() if k in params and v is not None}
    if "replace_existing" in params:
        filtered["replace_existing"] = True
    if filtered:
        task.set_script(**filtered)


def _apply_provenance(
    task: Any,
    rec: dict[str, Any] | None,
    *,
    diff_file: Path | None,
    manifest: dict[str, Any] | None,
    repo_dir: Path,
    entry_point: str,
    iteration: int,
    phase_idx: int,
    state: dict[str, Any],
) -> None:
    """Attach cryptographic git/binary/diff provenance and detect stale binaries."""
    logger = task.get_logger()
    rec = rec or {}
    manifest = manifest or {}

    live_repo_url = _run_cmd(["git", "-C", str(repo_dir), "remote", "get-url", "origin"])
    live_head = _run_cmd(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
    live_branch = _run_cmd(["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"])

    bin_sha = str(rec.get("git_sha") or "").strip()
    man_sha = str(manifest.get("git_sha") or "").strip()
    commit = bin_sha or man_sha or live_head
    branch = str(rec.get("git_branch") or manifest.get("git_branch") or live_branch).strip()
    repo_url = str(manifest.get("git_remote") or live_repo_url or str(repo_dir)).strip()

    eff_diff_path = diff_file
    if eff_diff_path is None and manifest.get("git_diff_file"):
        cand_p = Path(str(manifest["git_diff_file"]))
        if cand_p.exists():
            eff_diff_path = cand_p

    diff_text = ""
    diff_sha = ""
    if eff_diff_path is not None and eff_diff_path.exists():
        raw_bytes = eff_diff_path.read_bytes()
        diff_sha = _sha256_bytes(raw_bytes)
        diff_text = raw_bytes.decode("utf-8", errors="replace")

    with contextlib.suppress(Exception):
        _safe_set_script(
            task,
            repository=repo_url,
            branch=branch,
            commit=commit,
            diff=diff_text,
            working_dir=str(repo_dir),
            entry_point=entry_point or str(manifest.get("entry_point") or "run_with_clearml.sh"),
        )

    props: dict[str, str] = {}
    if commit:
        props["git_sha"] = commit
    if branch:
        props["git_branch"] = branch
    if rec.get("binary_sha256") or manifest.get("binary_sha256"):
        props["binary_sha256"] = str(rec.get("binary_sha256") or manifest.get("binary_sha256"))
    if rec.get("precision"):
        props["precision"] = str(rec["precision"])
    if rec.get("run_id") or manifest.get("run_id"):
        props["run_id"] = str(rec.get("run_id") or manifest.get("run_id"))
    if props:
        with contextlib.suppress(Exception):
            task.set_user_properties(**props)

    stale = False
    is_remote_cluster = str(rec.get("out") or "").startswith("/scratch/") or (
        entry_point is not None and ("cluster/" in entry_point or "aces/" in entry_point)
    )
    if (
        not is_remote_cluster
        and bin_sha
        and bin_sha.lower() != "unknown"
        and live_head
        and len(live_head) == 40
        and bin_sha != live_head
    ):
        stale = True
        msg = (
            f"[RED PROVENANCE MISMATCH phase={phase_idx} iter={iteration}] "
            f"Binary compiled git_sha={bin_sha} != live repo HEAD={live_head} (stale binary!)"
        )
        logger.report_text(msg, level=40, print_console=False)

    bin_diff_sha = str(rec.get("git_diff_sha256") or "").strip()
    if bin_diff_sha and diff_sha and bin_diff_sha != diff_sha:
        stale = True
        logger.report_text(
            f"[RED PROVENANCE DIFF MISMATCH phase={phase_idx} iter={iteration}] "
            f"Binary git_diff_sha256={bin_diff_sha[:12]} != launch diff file sha256={diff_sha[:12]}",
            level=40,
            print_console=False,
        )

    logger.report_scalar(
        "Audit/Provenance", "stale_binary_mismatch", 1.0 if stale else 0.0, iteration=iteration
    )

    uploaded = state.setdefault("uploaded_artifacts", [])
    if eff_diff_path is not None and eff_diff_path.exists():
        art_name = f"provenance_phase_{phase_idx:02d}_git_diff"
        if art_name not in uploaded:
            with contextlib.suppress(Exception):
                task.upload_artifact(name=art_name, artifact_object=str(eff_diff_path))
                uploaded.append(art_name)
    if manifest:
        art_name = f"provenance_phase_{phase_idx:02d}_manifest"
        if art_name not in uploaded:
            with contextlib.suppress(Exception):
                task.upload_artifact(name=art_name, artifact_object=manifest)
                uploaded.append(art_name)


def _report_auto_extras(
    logger: Any,
    event_name: str,
    rec: dict[str, Any],
    consumed: set[str],
    iteration: int,
    prefix: str = "",
) -> None:
    """Recursively log each unconsumed finite numeric scalar on its own chart to avoid mixed scales."""
    for key, val in rec.items():
        full_key = f"{prefix}{key}"
        if full_key in consumed or key in METADATA_SKIP_KEYS:
            continue
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            fval = float(val)
            if math.isfinite(fval):
                logger.report_scalar(
                    f"Extra/{event_name}/{full_key}", full_key, fval, iteration=iteration
                )
        elif isinstance(val, dict):
            _report_auto_extras(logger, event_name, val, consumed, iteration, prefix=f"{full_key}.")


def _record_phase_start(
    task: Any,
    ev: str,
    rec: dict[str, Any],
    state: dict[str, Any],
    *,
    diff_file: Path | None,
    manifest: dict[str, Any] | None,
    repo_dir: Path,
    entry_point: str,
) -> bool:
    """Track append-only multi-phase configs & hyperparameter diffs across resumes."""
    cfg = {k: v for k, v in rec.items() if k != "event"}
    step = _as_int(rec.get("start_gen"))
    if step is None:
        step = _as_int(rec.get("start_opt_step"))
    if step is None:
        step = _as_int(rec.get("opt_step"))
    if step is None:
        step = _as_int(rec.get("start_step")) or 0
    ts_unix = _as_int(rec.get("ts_unix")) or 0
    cfg_sha = _sha256_json(cfg)

    phases = state.setdefault("phases", [])
    for prev in phases:
        if (
            prev.get("step") == step
            and prev.get("ts_unix") == ts_unix
            and prev.get("sha256") == cfg_sha
        ):
            return False

    idx = len(phases)
    prev_cfg = phases[-1]["cfg"] if phases else None
    diff_items: dict[str, dict[str, Any]] = {}
    if isinstance(prev_cfg, dict):
        all_keys = sorted(set(prev_cfg) | set(cfg))
        for k in all_keys:
            if k in VOLATILE_PHASE_KEYS:
                continue
            ov = prev_cfg.get(k, "<unset>")
            nv = cfg.get(k, "<unset>")
            if ov != nv:
                diff_items[k] = {"old": ov, "new": nv}

    with contextlib.suppress(Exception):
        task.connect_configuration(cfg, name=f"{ev}_phase_{idx:02d}_step{step}")
    with contextlib.suppress(Exception):
        task.connect(cfg, name=f"{ev}_active")

    rep_iter = max(int(state.get("current_iter") or 0), step)
    logger = task.get_logger()
    logger.report_scalar("Phase/Retune", "phase_idx", float(idx), iteration=rep_iter)
    if diff_items:
        diff_summary = ", ".join(f"{k}: {v['old']} -> {v['new']}" for k, v in diff_items.items())
        logger.report_text(
            f"[PHASE {idx:02d} RETUNE step={step} ev={ev}] changed({len(diff_items)}): {diff_summary}",
            print_console=False,
        )
    else:
        logger.report_text(
            f"[PHASE {idx:02d} START step={step} ev={ev}] precision={cfg.get('precision', 'n/a')} "
            f"git_sha={str(cfg.get('git_sha', 'n/a'))[:10]}",
            print_console=False,
        )

    phases.append(
        {
            "phase_idx": idx,
            "event": ev,
            "step": step,
            "ts_unix": ts_unix,
            "sha256": cfg_sha,
            "diff_keys": list(diff_items),
            "cfg": cfg,
        }
    )

    # Update league calibration flags from ppo_start
    if "opp_greedy" in cfg:
        state["opp_greedy"] = bool(cfg["opp_greedy"])
    if cfg.get("league_rk_null") is not None:
        val = _as_float(cfg.get("league_rk_null"))
        if val is not None:
            state["league_rk_null"] = val
    elif state.get("opp_greedy") and state.get("league_rk_null") == 2.50:
        state["league_rk_null"] = 2.55

    # Report cumulative phase history table
    rows = [["Phase", "Event", "Step", "Precision", "Git SHA", "Changed Keys"]]
    for ph in phases:
        pc = ph.get("cfg") or {}
        rows.append(
            [
                f"{ph['phase_idx']:02d}",
                str(ph["event"]),
                str(ph["step"]),
                str(pc.get("precision", "n/a")),
                str(pc.get("git_sha", "n/a"))[:12],
                ", ".join(ph.get("diff_keys") or []) or "(initial)",
            ]
        )
    with contextlib.suppress(Exception):
        logger.report_table(
            title="Phase/Retune History", series="phases", iteration=rep_iter, table_plot=rows
        )

    _apply_provenance(
        task,
        rec,
        diff_file=diff_file,
        manifest=manifest,
        repo_dir=repo_dir,
        entry_point=entry_point,
        iteration=rep_iter,
        phase_idx=idx,
        state=state,
    )
    state["current_iter"] = rep_iter
    return True


def _eval_title_for(rec: dict[str, Any]) -> tuple[str, str]:
    """Return tier/opponent-scoped (main_title, combat_title) — ZERO hardcoded (1024g)!"""
    ev = str(rec.get("event") or "").lower()
    tier = str(rec.get("tier") or rec.get("eval_tier") or rec.get("eval_kind") or "").lower()
    opp = str(rec.get("opponent") or rec.get("opponent_role") or "").lower()
    if "mortal" in opp or "mortal" in tier or ev == "gauntlet_result":
        return "Eval/Mortal_v4", "Eval/Mortal_v4_Combat"
    if ev == "ppo_eval_audit" or "audit" in tier or "audit" in opp:
        return "Eval/TierA_Audit_1v3", "Eval/TierA_Audit_1v3_Combat"
    if (
        ev == "ppo_eval_prev_best"
        or "prev_best" in tier
        or "prev_best" in opp
        or opp == "previous_best"
    ):
        return "Eval/TierA_PrevBest_1v3", "Eval/TierA_PrevBest_1v3_Combat"
    if ev == "ppo_eval_holdout" or "holdout" in tier or "tier_b" in tier or "tierb" in tier:
        return "Eval/TierB_Holdout", "Eval/TierB_Holdout_Combat"
    if ev == "eval_v71" and not tier and not opp:
        return "Eval/Standalone_v71", "Eval/Standalone_v71_Combat"
    return "Eval/TierA_Anchor_1v3", "Eval/TierA_Anchor_1v3_Combat"


def _event_dedup_check(
    state: dict[str, Any],
    bucket: str,
    key: str,
    *,
    monotonic_step: int | None = None,
    monotonic_bucket: str | None = None,
    allow_equal_step: bool = False,
) -> bool:
    seen = state.setdefault("logged_events", {}).setdefault(bucket, [])
    if key in seen:
        return False
    if monotonic_step is not None:
        hw_key = monotonic_bucket or bucket
        hw_map = state.setdefault("bucket_high_water", {})
        hw = _as_int(hw_map.get(hw_key))
        if hw is None and hw_key == bucket:
            for prev in seen:
                pv = _as_int(prev)
                if pv is not None and (hw is None or pv > hw):
                    hw = pv
        if hw is not None:
            hw_map[hw_key] = hw
            if (monotonic_step < hw) if allow_equal_step else (monotonic_step <= hw):
                return False
        hw_map[hw_key] = monotonic_step if hw is None else max(hw, monotonic_step)
    seen.append(key)
    return True


def _report_eval_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    ev_name = str(rec.get("event") or "ppo_anchor_eval")
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    main_title, _combat_title = _eval_title_for(rec)
    dedup_key = f"{main_title}:{gen}:{rec.get('eval_seed', '')}"
    if not _event_dedup_check(
        state,
        "evals",
        dedup_key,
        monotonic_step=gen,
        monotonic_bucket=f"evals:{main_title}",
        allow_equal_step=True,
    ):
        return False

    logger = task.get_logger()
    consumed: set[str] = {"eval_seed"}

    def rep(title: str, series: str, val: Any, key_mark: str | None = None) -> None:
        if key_mark:
            consumed.add(key_mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=gen)

    # Scale-pure Eval charts: never mix Delta Pt / D* / Mean Rank / Rank Delta / Rates / Counts / Timing / Scores.
    for key in (
        "delta_pt_10d",
        "delta_pt_9d",
        "delta_pt_7d",
        "best_delta_pt_10d",
        "prev_best_delta_pt_10d",
    ):
        if key in rec:
            rep(f"{main_title}/Delta Pt", key, rec.get(key), key)

    for key in ("d_star_phoenix", "stable_rank_phoenix", "d_star"):
        if key in rec:
            rep(f"{main_title}/D-Star Phoenix", key, rec.get(key), key)

    for key in ("candidate_mean_rank", "mean_rank"):
        if key in rec:
            rep(f"{main_title}/Mean Rank", key, rec.get(key), key)

    for key in ("rank_delta", "se_rank_delta", "fixed_vs_rotated_gap"):
        if key in rec:
            rep(f"{main_title}/Rank Delta", key, rec.get(key), key)

    for key in ("promoted", "is_best"):
        if key in rec:
            consumed.add(key)
            flag_v = _as_flag(rec.get(key))
            if flag_v is not None:
                logger.report_scalar(f"{main_title}/Promotion", key, flag_v, iteration=gen)

    for key in ("wall_blocks", "completed_hanchan", "n_hanchans"):
        if key in rec:
            rep(f"{main_title}/Eval Counts", key, rec.get(key), key)

    if "elapsed_ms" in rec:
        rep(f"{main_title}/Eval Timing (ms)", "elapsed_ms", rec.get("elapsed_ms"), "elapsed_ms")
    if "wall_sec" in rec:
        rep(f"{main_title}/Eval Runtime (s)", "wall_sec", rec.get("wall_sec"), "wall_sec")
    if "hanchans_per_sec" in rec:
        rep(
            f"{main_title}/Eval Throughput (g/s)",
            "hanchans_per_sec",
            rec.get("hanchans_per_sec"),
            "hanchans_per_sec",
        )

    for key in ("score_conservation_errors", "illegal_reaction_count", "p4_zero_replicates"):
        if key in rec:
            rep(f"{main_title}/Eval Integrity Errors", key, rec.get(key), key)

    for ci_key, chart_sub, lo_lbl, hi_lbl in (
        ("ci_95", "Rank Delta", "rank_delta_ci_lo", "rank_delta_ci_hi"),
        ("d_star_ci_95", "D-Star Phoenix", "d_star_ci_lo", "d_star_ci_hi"),
        ("d_star_ci95", "D-Star Phoenix", "d_star_ci_lo", "d_star_ci_hi"),
        ("pt10_ci_95", "Delta Pt", "pt10_ci_lo", "pt10_ci_hi"),
        ("delta_pt_10d_ci95", "Delta Pt", "pt10_ci_lo", "pt10_ci_hi"),
    ):
        ci = rec.get(ci_key)
        if isinstance(ci, list) and len(ci) == 2:
            consumed.add(ci_key)
            rep(f"{main_title}/{chart_sub}", lo_lbl, ci[0])
            rep(f"{main_title}/{chart_sub}", hi_lbl, ci[1])
    if "ci_low" in rec or "ci_high" in rec:
        if "ci_low" in rec:
            rep(f"{main_title}/Rank Delta", "rank_delta_ci_lo", rec.get("ci_low"), "ci_low")
        if "ci_high" in rec:
            rep(f"{main_title}/Rank Delta", "rank_delta_ci_hi", rec.get("ci_high"), "ci_high")

    completed = _as_float(rec.get("completed_hanchan") or rec.get("n_hanchans")) or 0.0
    placements = rec.get("placements_first_to_fourth") or rec.get("rank_counts")
    if isinstance(placements, list) and len(placements) == 4:
        consumed.add("placements_first_to_fourth")
        consumed.add("rank_counts")
        tot = completed if completed > 0 else float(sum(int(x) for x in placements))
        if tot > 0:
            pl_rows = [["Place", "Count", "Rate (%)"]]
            for idx, lbl in enumerate(("p1_rate", "p2_rate", "p3_rate", "p4_rate")):
                rate = float(placements[idx]) / tot
                rep(f"{main_title}/Placement Rates", lbl, rate)
                pl_rows.append(
                    [
                        f"{idx + 1}st"
                        if idx == 0
                        else f"{idx + 1}th"
                        if idx == 3
                        else ("2nd" if idx == 1 else "3rd"),
                        str(placements[idx]),
                        f"{rate * 100:.2f}",
                    ]
                )
            with contextlib.suppress(Exception):
                logger.report_table(
                    title=f"{main_title}/Placements",
                    series=f"iter_{gen}",
                    iteration=gen,
                    table_plot=pl_rows,
                )

    seat_ranks = rec.get("rank_by_focal_seat")
    if isinstance(seat_ranks, list) and len(seat_ranks) == 4:
        consumed.add("rank_by_focal_seat")
        for idx in range(4):
            rep(f"{main_title}/Mean Rank", f"seat{idx}_rank", seat_ranks[idx])

    round_labels = ("E1_E2", "E3_E4", "S1_S2", "S3_S4")
    for arr_key, side_pfx in (("cand_fuuro_by_round", "cand"), ("ref_fuuro_by_round", "ref")):
        arr = rec.get(arr_key)
        if isinstance(arr, list) and len(arr) == 4:
            consumed.add(arr_key)
            for idx, rlbl in enumerate(round_labels):
                rep(f"{main_title}/Fuuro By Round", f"{side_pfx}_{rlbl}", arr[idx])

    for key in ("riichi_rate", "call_rate"):
        if key in rec:
            rep(f"{main_title}/Combat Strategy & Defense Rates", key, rec.get(key), key)

    # Direct top-level dWin/dHoujuu (and eval_v71 snake_case aliases)
    direct_dwin = _as_float(rec.get("dWin"))
    if "dWin" in rec:
        consumed.add("dWin")
    if direct_dwin is None and "d_win" in rec:
        direct_dwin = _as_float(rec.get("d_win"))
    if "d_win" in rec:
        consumed.add("d_win")

    direct_dhj = _as_float(rec.get("dHoujuu"))
    if "dHoujuu" in rec:
        consumed.add("dHoujuu")
    if direct_dhj is None and "d_houjuu" in rec:
        direct_dhj = _as_float(rec.get("d_houjuu"))
    if "d_houjuu" in rec:
        consumed.add("d_houjuu")

    combat = rec.get("combat")
    if isinstance(combat, dict):
        for key in ("cand_mean_score", "ref_mean_score"):
            if key in combat:
                rep(f"{main_title}/Combat Mean Score", key, combat.get(key), f"combat.{key}")
        c_sc, r_sc = (
            _as_float(combat.get("cand_mean_score")),
            _as_float(combat.get("ref_mean_score")),
        )
        if c_sc is not None and r_sc is not None:
            rep(f"{main_title}/Combat Score Diff", "score_diff", c_sc - r_sc)

        for key in (
            "cand_win_per_game",
            "ref_win_per_game",
            "cand_ron_per_game",
            "ref_ron_per_game",
            "cand_tsumo_per_game",
            "ref_tsumo_per_game",
            "cand_houjuu_per_game",
            "ref_houjuu_per_game",
        ):
            if key in combat:
                rep(
                    f"{main_title}/Combat Win & Houjuu Rates", key, combat.get(key), f"combat.{key}"
                )

        for key in (
            "cand_riichi_rate",
            "ref_riichi_rate",
            "cand_call_rate",
            "ref_call_rate",
            "cand_opp_riichi_call_rate",
            "ref_opp_riichi_call_rate",
            "cand_bust_rate",
            "ref_bust_rate",
            "cand_tedashi_frac",
            "ref_tedashi_frac",
        ):
            if key in combat:
                rep(
                    f"{main_title}/Combat Strategy & Defense Rates",
                    key,
                    combat.get(key),
                    f"combat.{key}",
                )

        c_win = _as_float(combat.get("cand_win_per_game"))
        r_win = _as_float(combat.get("ref_win_per_game"))
        c_ron, c_ts = (
            _as_float(combat.get("cand_ron_per_game")),
            _as_float(combat.get("cand_tsumo_per_game")),
        )
        r_ron, r_ts = (
            _as_float(combat.get("ref_ron_per_game")),
            _as_float(combat.get("ref_tsumo_per_game")),
        )
        c_hj, r_hj = (
            _as_float(combat.get("cand_houjuu_per_game")),
            _as_float(combat.get("ref_houjuu_per_game")),
        )
        if c_win is None and c_ron is not None and c_ts is not None:
            c_win = c_ron + c_ts
            rep(f"{main_title}/Combat Win & Houjuu Rates", "cand_win_per_game", c_win)
        if r_win is None and r_ron is not None and r_ts is not None:
            r_win = r_ron + r_ts
            rep(f"{main_title}/Combat Win & Houjuu Rates", "ref_win_per_game", r_win)
        if direct_dwin is None and c_win is not None and r_win is not None:
            direct_dwin = c_win - r_win
        if direct_dhj is None and c_hj is not None and r_hj is not None:
            direct_dhj = c_hj - r_hj

    if direct_dwin is not None:
        rep(f"{main_title}/Combat Deltas", "dWin", direct_dwin)
    if direct_dhj is not None:
        rep(f"{main_title}/Combat Deltas", "dHoujuu", direct_dhj)
    if direct_dwin is not None and direct_dhj is not None:
        rep(f"{main_title}/Combat Deltas", "dWin_minus_dHoujuu", direct_dwin - direct_dhj)

    _report_auto_extras(logger, ev_name, rec, consumed, gen)
    logger.report_text(
        f"[{main_title} iter={gen}] blocks={rec.get('wall_blocks')} games={rec.get('completed_hanchan') or rec.get('n_hanchans')} "
        f"rk={rec.get('candidate_mean_rank') or rec.get('mean_rank')} dRk={rec.get('rank_delta')} "
        f"D*={rec.get('d_star_phoenix') or rec.get('stable_rank_phoenix') or rec.get('d_star')} pt10={rec.get('delta_pt_10d')}",
        print_console=False,
    )
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_val_bc_event(
    task: Any, rec: dict[str, Any], state: dict[str, Any], *, is_bc: bool = False
) -> bool:
    ev_name = str(rec.get("event") or ("bc_val" if is_bc else "ppo_val_bc"))
    step = _as_int(rec.get("generation")) if not is_bc else None
    if step is None and not is_bc:
        step = _as_int(rec.get("done_generations"))
    if step is None:
        step = _as_int(rec.get("opt_step"))
    if step is None:
        step = _as_int(rec.get("step"))
    if step is None:
        step = _as_int(rec.get("chunk")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, f"val_{ev_name}", str(step), monotonic_step=step):
        return False

    logger = task.get_logger()
    consumed: set[str] = set()
    prefix = "BC Val" if is_bc else "Val BC"

    def rep(title: str, series: str, val: Any, mark: str | None = None) -> None:
        if mark:
            consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=step)

    for key in ("val_ce", "train_ce", "best_val_ce", "val_entropy", "train_entropy"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Loss", key, rec.get(key), key)
    if "ce_gap" in rec:
        rep(f"{prefix}/Houou 2026 CE Gap", "ce_gap", rec.get("ce_gap"), "ce_gap")
    for key in ("val_top1", "val_top3"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Accuracy", key, rec.get(key), key)
    for key in ("val_ms", "elapsed_ms"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Timing (ms)", key, rec.get(key), key)
    for key in ("val_decisions", "val_trainable"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Eval Counts", key, rec.get(key), key)
    if "val_bc_games_completed" in rec:
        rep(
            f"{prefix}/Houou 2026 Games",
            "val_bc_games_completed",
            rec.get("val_bc_games_completed"),
            "val_bc_games_completed",
        )
    if "decisions_seen" in rec:
        rep(
            f"{prefix}/Houou 2026 Total Decisions",
            "decisions_seen",
            rec.get("decisions_seen"),
            "decisions_seen",
        )
    for key in ("val_bc_games_skipped", "nonfinite_skips"):
        if key in rec:
            rep(f"{prefix}/Houou 2026 Skips", key, rec.get(key), key)
    if "eff_lr" in rec:
        rep(f"{prefix}/Learning Rate", "eff_lr", rec.get("eff_lr"), "eff_lr")
    if "grad_norm" in rec:
        rep(f"{prefix}/Grad Norm", "grad_norm", rec.get("grad_norm"), "grad_norm")
    if "train_dec_per_s" in rec:
        rep(
            f"{prefix}/Throughput (dec/s)",
            "train_dec_per_s",
            rec.get("train_dec_per_s"),
            "train_dec_per_s",
        )
    if "epoch_pct" in rec:
        rep(f"{prefix}/Epoch (%)", "epoch_pct", rec.get("epoch_pct"), "epoch_pct")

    for key in ("val_discard_ce", "val_call_ce", "val_riichi_ce"):
        if key in rec:
            rep(f"{prefix}/Per-Action CE", key, rec.get(key), key)
    for key in (
        "val_discard_top1",
        "val_discard_top3",
        "val_call_top1",
        "val_call_f1",
        "val_call_prec",
        "val_call_rec",
        "val_riichi_top1",
        "val_riichi_f1",
        "val_riichi_prec",
        "val_riichi_rec",
    ):
        if key in rec:
            rep(f"{prefix}/Per-Action Acc & F1", key, rec.get(key), key)
    for key in ("val_discard_n", "val_call_n", "val_riichi_n"):
        if key in rec:
            rep(f"{prefix}/Per-Action Counts", key, rec.get(key), key)

    for key in ("val_value_loss", "train_value_loss", "val_brier", "val_value_top1"):
        if key in rec:
            rep(f"{prefix}/Critic Loss", key, rec.get(key), key)
    p_mean = rec.get("val_p_mean")
    if isinstance(p_mean, list) and len(p_mean) == 4:
        consumed.add("val_p_mean")
        for idx, lbl in enumerate(("p_1st", "p_2nd", "p_3rd", "p_4th")):
            rep(f"{prefix}/Critic Rank Balance", lbl, p_mean[idx])

    for key in (
        "val_logit_std",
        "val_logit_max_abs",
        "val_logit_range",
        "val_max_abs_logit",
        "max_abs_logit",
    ):
        if key in rec:
            rep(f"{prefix}/Logit Magnitude", key, rec.get(key), key)
    if "val_mean_conf" in rec:
        rep(f"{prefix}/Mean Confidence", "val_mean_conf", rec.get("val_mean_conf"), "val_mean_conf")
    if "val_overconf" in rec:
        rep(f"{prefix}/Overconfidence", "val_overconf", rec.get("val_overconf"), "val_overconf")

    for key in (
        "val_b1_loss",
        "b1_ownership_nll",
        "val_b1_nll",
        "b1_brier",
        "val_b2a_loss",
        "val_b2b_loss",
        "b2_tenpai_auroc",
        "val_b2_tenpai_auroc",
        "b2_wait_auroc",
        "val_b3_hl_loss",
        "b3_hlgauss_ev",
        "val_b3_hlgauss_ev",
        "val_b3_cls_loss",
        "b3_outcome_ce",
    ):
        if key in rec:
            rep(f"{prefix}/Belief Heads", key, rec.get(key), key)

    for key in (
        "g1_min_head_std",
        "g1_min_head_mean",
        "g1_max_head_mean",
        "g1_sat_lt005_max",
        "g1_sat_gt095_max",
    ):
        if key in rec:
            rep(f"{prefix}/G1 Health Stats", key, rec.get(key), key)
    for key in ("g1_dead_heads", "g1_dead_heads_count"):
        if key in rec:
            rep(f"{prefix}/G1 Dead Heads", key, rec.get(key), key)
    for key in ("ln_gamma_min", "ln_gamma_max"):
        if key in rec:
            rep(f"{prefix}/Norm Gamma Health", key, rec.get(key), key)
    if "attnres_q_max_abs" in rec:
        rep(
            f"{prefix}/AttnRes Health",
            "attnres_q_max_abs",
            rec.get("attnres_q_max_abs"),
            "attnres_q_max_abs",
        )

    for key in ("w2d_rms", "w2d_max_rms"):
        if key in rec:
            rep(f"{prefix}/Weight RMS Health", key, rec.get(key), key)
    for key in ("w2d_enc_l2", "w2d_scorer_l2", "w2d_critic_l2", "w2d_belief_l2"):
        if key in rec:
            rep(f"{prefix}/Weight L2 Norms", key, rec.get(key), key)

    _report_auto_extras(logger, ev_name, rec, consumed, step)
    logger.report_text(
        f"[{ev_name} iter={step}] val_ce={rec.get('val_ce')} top1={rec.get('val_top1')} "
        f"disc1={rec.get('val_discard_top1')} call_f1={rec.get('val_call_f1')} "
        f"riichi_f1={rec.get('val_riichi_f1')} v_loss={rec.get('val_value_loss')}",
        print_console=False,
    )
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_bc_chunk_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    step = _as_int(rec.get("opt_step"))
    if step is None:
        step = _as_int(rec.get("step"))
    if step is None:
        step = _as_int(rec.get("chunk")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "bc_chunk", str(step), monotonic_step=step):
        return False

    logger = task.get_logger()
    consumed: set[str] = set()

    def rep(title: str, series: str, val: Any, mark: str) -> None:
        consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=step)

    for key in ("ce", "ce_loss", "train_ce", "policy_loss", "loss"):
        if key in rec:
            rep("BC/Train Loss", key, rec.get(key), key)
    for key in ("entropy", "train_entropy", "top1"):
        if key in rec:
            rep("BC/Train Entropy & Acc", key, rec.get(key), key)
    for key in ("val_loss", "value_loss", "train_value_loss", "brier", "hlgauss_loss"):
        if key in rec:
            rep("BC/Train Critic", key, rec.get(key), key)
    for key in (
        "b1_loss",
        "b2_loss",
        "b2a_loss",
        "b2b_loss",
        "b2_tenpai_loss",
        "b2_wait_loss",
        "b3_loss",
        "b3_hl_loss",
        "b3_hlgauss_loss",
        "b3_cls_loss",
    ):
        if key in rec:
            rep("BC/Train Belief", key, rec.get(key), key)
    for key in ("lr", "eff_lr", "enc_lr", "scorer_lr", "critic_lr"):
        if key in rec:
            rep("BC/Learning Rate", key, rec.get(key), key)
    for key in ("grad_norm", "grad_norm_mean", "grad_norm_max"):
        if key in rec:
            rep("BC/Grad Norm", key, rec.get(key), key)
    if "grad_clip_frac" in rec:
        rep("BC/Grad Clip Frac", "grad_clip_frac", rec.get("grad_clip_frac"), "grad_clip_frac")
    for key in (
        "skips",
        "nonfinite_skips",
        "overflows",
        "cand_cap_overflow_dec",
        "bc_games_skipped",
        "games_skipped",
    ):
        if key in rec:
            rep("BC/Stability", key, rec.get(key), key)
    for key in ("dec_per_s", "train_dec_per_s"):
        if key in rec:
            rep("BC/Throughput (dec/s)", key, rec.get(key), key)
    for key in ("chunk_ms", "elapsed_ms"):
        if key in rec:
            rep("BC/Chunk Latency (ms)", key, rec.get(key), key)
    if "decisions_seen" in rec:
        rep(
            "BC/Progress (Total Decisions)",
            "decisions_seen",
            rec.get("decisions_seen"),
            "decisions_seen",
        )
    for key in ("decisions", "trainable_decisions"):
        if key in rec:
            rep("BC/Chunk Size (Decisions)", key, rec.get(key), key)
    if "epoch_pct" in rec:
        rep("BC/Progress (Epoch %)", "epoch_pct", rec.get("epoch_pct"), "epoch_pct")
    if "epoch" in rec:
        rep("BC/Progress (Epoch)", "epoch", rec.get("epoch"), "epoch")
    if "steps" in rec:
        rep("BC/Progress (Steps Per Chunk)", "steps", rec.get("steps"), "steps")
    for key in ("bc_games_completed", "games_completed"):
        if key in rec:
            rep("BC/Progress (Games Completed)", key, rec.get(key), key)

    _report_auto_extras(logger, "bc_chunk", rec, consumed, step)
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_bc_done_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    step = (
        _as_int(rec.get("opt_step"))
        or _as_int(rec.get("updates"))
        or int(state.get("current_iter") or 0)
    )
    if not _event_dedup_check(state, "bc_done", str(step), monotonic_step=step):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    for key in (
        "ce_loss",
        "entropy",
        "value_loss",
        "nonfinite_skips",
        "skips",
        "overflows",
        "decisions",
        "decisions_seen",
        "trainable_decisions",
        "chunks",
        "steps_this_run",
        "elapsed_ms",
        "best_val_ce",
        "val_ce",
        "val_top1",
        "val_entropy",
        "val_value_loss",
        "val_brier",
    ):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar(f"BC/Done/{key}", key, fval, iteration=step)
    _report_auto_extras(logger, "bc_done", rec, consumed, step)
    with contextlib.suppress(Exception):
        task.upload_artifact(name="bc_done_summary", artifact_object=rec)
    logger.report_text(
        f"[bc_done iter={step}] ce={rec.get('ce_loss')} val_ce={rec.get('val_ce')} ckpt={rec.get('checkpoint')}",
        print_console=False,
    )
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_weight_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "wdiag", str(gen), monotonic_step=gen):
        return False

    logger = task.get_logger()
    consumed: set[str] = set()

    def rep(title: str, series: str, val: Any, mark: str | None = None) -> None:
        if mark:
            consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=gen)

    for key in (
        "enc_rel_drift",
        "enc_win_step",
        "attn_res_rel_drift",
        "scorer_rel_drift",
        "score_net_rel_drift",
        "critic_rel_drift",
        "weights_2d_rel_drift",
        "biases_rel_drift",
        "norms_rel_drift",
        "embeddings_rel_drift",
        "enc_block_max_rel_drift",
    ):
        if key in rec:
            rep("WeightDiag/Drift", key, rec.get(key), key)

    if "score3_w_norm" in rec:
        rep("WeightDiag/Score3 W Norm", "score3_w_norm", rec.get("score3_w_norm"), "score3_w_norm")
    if "enc_block_max_idx" in rec:
        rep(
            "WeightDiag/Max Drift Block Idx",
            "enc_block_max_idx",
            rec.get("enc_block_max_idx"),
            "enc_block_max_idx",
        )

    for key in (
        "enc_win_cos",
        "attn_res_win_cos",
        "scorer_win_cos",
        "score_net_win_cos",
        "critic_win_cos",
    ):
        if key in rec:
            rep("WeightDiag/Window Cos", key, rec.get(key), key)

    for key in (
        "enc_r2",
        "enc_win_r2_4",
        "attn_res_r2",
        "scorer_r2",
        "score_net_r2",
        "score_net_win_r2_4",
        "critic_r2",
    ):
        if key in rec:
            rep("WeightDiag/Diffusion R2", key, rec.get(key), key)

    for key in (
        "enc_l2_snr",
        "attn_res_l2_snr",
        "scorer_l2_snr",
        "score_net_l2_snr",
        "critic_l2_snr",
        "adamw_l2_snr",
    ):
        if key in rec:
            rep("WeightDiag/L2 SNR", key, rec.get(key), key)

    # Compute exact derived cumulative enc R^2 from rel_drift and win_step stream.
    estep = _as_float(rec.get("enc_win_step"))
    edrift = _as_float(rec.get("enc_rel_drift"))
    if estep is not None:
        state["enc_step_sq_sum"] = float(state.get("enc_step_sq_sum") or 0.0) + estep * estep
        state["enc_step_count"] = int(state.get("enc_step_count") or 0) + 1
        if edrift is not None and state["enc_step_count"] >= 2 and state["enc_step_sq_sum"] > 1e-18:
            rep(
                "WeightDiag/Diffusion R2",
                "enc_r2_derived",
                (edrift * edrift) / state["enc_step_sq_sum"],
            )

    for key in (
        "bf16_flip_frac_enc",
        "bf16_flip_frac_scorer",
        "bf16_flip_frac_score_net",
        "bf16_flip_frac_critic",
        "step_bf16_flip_frac_enc",
        "step_bf16_flip_frac_actor",
        "step_bf16_flip_frac_critic",
    ):
        if key in rec:
            rep("WeightDiag/BF16 Flip Rate", key, rec.get(key), key)
    if "bf16_median_ulp_delta_enc" in rec:
        rep(
            "WeightDiag/BF16 ULP Delta",
            "bf16_median_ulp_delta_enc",
            rec.get("bf16_median_ulp_delta_enc"),
            "bf16_median_ulp_delta_enc",
        )

    for key in ("ln_gamma_min", "ln_gamma_max"):
        if key in rec:
            rep("WeightDiag/LN Gamma", key, rec.get(key), key)
    if "ln_gamma_neg_count" in rec:
        rep(
            "WeightDiag/LN Gamma Neg Count",
            "ln_gamma_neg_count",
            rec.get("ln_gamma_neg_count"),
            "ln_gamma_neg_count",
        )
    if "attnres_q_max_abs" in rec:
        rep(
            "WeightDiag/AttnRes Health",
            "attnres_q_max_abs",
            rec.get("attnres_q_max_abs"),
            "attnres_q_max_abs",
        )

    for key in ("w2d_rms", "w2d_max_rms"):
        if key in rec:
            rep("WeightDiag/Weight RMS Health", key, rec.get(key), key)
    for key in ("w2d_enc_l2", "w2d_scorer_l2", "w2d_critic_l2", "w2d_belief_l2"):
        if key in rec:
            rep("WeightDiag/Weight L2 Norms", key, rec.get(key), key)

    top5 = rec.get("top5_policy_drift")
    if isinstance(top5, list) and top5:
        consumed.add("top5_policy_drift")
        parts = [
            f"{item.get('name')}={item.get('rel_drift')}(step={item.get('win_step')},cos={item.get('win_cos')})"
            for item in top5
            if isinstance(item, dict)
        ]
        if parts:
            logger.report_text(
                f"[wdiag gen {gen}] enc_max_blk={rec.get('enc_block_max_idx')}:{rec.get('enc_block_max_rel_drift')} "
                f"top5=[{', '.join(parts)}]",
                print_console=False,
            )

    _report_auto_extras(logger, "ppo_weight_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_fp8_dict(
    logger: Any, fp8: dict[str, Any], iteration: int, consumed: set[str], prefix: str = ""
) -> None:
    fp8_groups = (
        ("FP8/Scales", ("e4m3_scale_min", "e4m3_scale_max", "e5m2_scale_min", "e5m2_scale_max")),
        (
            "FP8/Saturation Ratios",
            (
                "e4m3_sat_ratio_max",
                "e4m3_pre_sat_max",
                "e5m2_sat_ratio_max",
                "e5m2_pre_sat_max",
                "rollout_scale_rel_diff_max",
            ),
        ),
        (
            "FP8/Slot & Overflow Counts",
            (
                "e4m3_sat_slots",
                "e4m3_active_slots",
                "e4m3_overflow_steps",
                "e4m3_overflow_slots",
                "e5m2_active_slots",
                "e5m2_overflow_steps",
                "e5m2_underflow_slots",
                "nonfinite_slots",
            ),
        ),
        ("FP8/Scale Updates", ("scale_updates",)),
    )
    for title, keys in fp8_groups:
        for key in keys:
            if key in fp8:
                consumed.add(f"{prefix}{key}")
                fval = _as_float(fp8.get(key))
                if fval is not None:
                    logger.report_scalar(title, key, fval, iteration=iteration)


def _report_fp8_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "fp8_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    _report_fp8_dict(logger, rec, gen, consumed)
    _report_auto_extras(logger, "ppo_fp8_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_probe_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "probe_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    for key in ("probe_enc_logit_var_share", "probe_enc_head_logit_cos", "probe_enc_kl_share"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("Probe/Enc_vs_Head Shares", key, fval, iteration=gen)
    for key in ("probe_kl_enc_only", "probe_kl_total"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("Probe/Enc_vs_Head KL", key, fval, iteration=gen)
    _report_auto_extras(logger, "ppo_probe_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_matrix_safe(
    logger: Any,
    title: str,
    series: str,
    mat_data: Any,
    iteration: int,
    *,
    xaxis: str = "Col",
    yaxis: str = "Row",
    xlabels: list[str] | None = None,
    ylabels: list[str] | None = None,
) -> None:
    if not isinstance(mat_data, list) or not mat_data or not isinstance(mat_data[0], list):
        return
    import numpy as np

    arr = np.asarray(mat_data, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return
    nrows, ncols = arr.shape
    xl = xlabels if (xlabels and len(xlabels) == ncols) else [str(i) for i in range(ncols)]
    yl = ylabels if (ylabels and len(ylabels) == nrows) else [str(i) for i in range(nrows)]
    with contextlib.suppress(Exception):
        logger.report_matrix(
            title=title,
            series=series,
            matrix=arr,
            iteration=iteration,
            xaxis=xaxis,
            yaxis=yaxis,
            xlabels=xl,
            ylabels=yl,
        )


def _report_g1_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "g1_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()

    for key in (
        "g1_sat_lt005_max",
        "g1_sat_gt095_max",
        "g1_min_head_std",
        "g1_min_head_mean",
        "g1_max_head_mean",
        "g1_mean_min",
        "g1_mean_max",
    ):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("G1/Health Stats", key, fval, iteration=gen)
    for key in ("g1_dead_heads_count", "g1_dead_heads"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("G1/Dead Heads", key, fval, iteration=gen)

    for arr_key, chart in (
        ("g1_mean", "G1/Per-Layer Mean"),
        ("g1_frac_lt005", "G1/Per-Layer Sat <0.05"),
        ("g1_frac_gt095", "G1/Per-Layer Sat >0.95"),
    ):
        arr = rec.get(arr_key)
        if isinstance(arr, list) and arr and not isinstance(arr[0], list):
            consumed.add(arr_key)
            for idx, v in enumerate(arr):
                fv = _as_float(v)
                if fv is not None:
                    logger.report_scalar(chart, f"L{idx}", fv, iteration=gen)

    for mat_key, series_lbl in (
        ("g1_head_means", "head_mean_gate"),
        ("g1_layer_head_means", "head_mean_gate"),
        ("g1_head_stds", "head_std_gate"),
        ("g1_head_sat_lt005", "head_sat_lt005"),
        ("g1_head_sat_gt095", "head_sat_gt095"),
    ):
        if mat_key in rec:
            consumed.add(mat_key)
            mat = rec[mat_key]
            nrows = len(mat) if isinstance(mat, list) else 0
            ncols = len(mat[0]) if (nrows > 0 and isinstance(mat[0], list)) else 0
            _report_matrix_safe(
                logger,
                "G1/Layer_x_Head_Heatmap",
                series_lbl,
                mat,
                gen,
                xaxis="Head",
                yaxis="Layer",
                xlabels=[f"H{j}" for j in range(ncols)],
                ylabels=[f"L{i}" for i in range(nrows)],
            )

    _report_auto_extras(logger, "ppo_g1_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_attnres_diag_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "attnres_diag", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()

    for key in ("attnres_entropy_mean", "attnres_max_weight"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("AttnRes/Mixing Stats", key, fval, iteration=gen)
    for key in ("attnres_query_norm_max", "attnres_q_max_abs"):
        if key in rec:
            consumed.add(key)
            fval = _as_float(rec.get(key))
            if fval is not None:
                logger.report_scalar("AttnRes/Query Norm", key, fval, iteration=gen)
    if "attnres_eff_depth" in rec:
        consumed.add("attnres_eff_depth")
        fval = _as_float(rec.get("attnres_eff_depth"))
        if fval is not None:
            logger.report_scalar(
                "AttnRes/Effective Depth", "attnres_eff_depth", fval, iteration=gen
            )

    for mat_key in ("weights", "depth_weights", "attnres_weights", "mixing_matrix"):
        if mat_key in rec:
            consumed.add(mat_key)
            mat = rec[mat_key]
            nrows = len(mat) if isinstance(mat, list) else 0
            ncols = len(mat[0]) if (nrows > 0 and isinstance(mat[0], list)) else 0
            _report_matrix_safe(
                logger,
                "AttnRes/Depth_Mixing_Weights",
                mat_key,
                mat,
                gen,
                xaxis="Source Sublayer",
                yaxis="Target Sublayer",
                xlabels=[f"S{j}" for j in range(ncols)],
                ylabels=[f"T{i}" for i in range(nrows)],
            )

    _report_auto_extras(logger, "ppo_attnres_diag", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_pfsp_table_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None:
        gen = _as_int(rec.get("opt_step")) or int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "pfsp_table", str(gen), monotonic_step=gen):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()

    entries = rec.get("opponents") or rec.get("pool") or rec.get("entries")
    if isinstance(entries, list) and entries:
        consumed.update({"opponents", "pool", "entries"})
        cols = [
            "Opponent",
            "Tier",
            "Weight",
            "Games",
            "Mean Rank",
            "D*",
            "Delta Pt10d",
            "Wilson LCB",
        ]
        rows = [cols]
        for ent in entries:
            if not isinstance(ent, dict):
                continue
            rows.append(
                [
                    str(ent.get("name") or ent.get("opponent") or ""),
                    str(ent.get("tier") or ""),
                    audit_v71.fmt(ent.get("weight") or ent.get("sample_prob"), ".4f"),
                    str(ent.get("games") or ent.get("completed_hanchan") or 0),
                    audit_v71.fmt(ent.get("mean_rank"), ".4f"),
                    audit_v71.fmt(ent.get("d_star"), ".2f"),
                    audit_v71.fmt(ent.get("delta_pt_10d"), "+.2f"),
                    audit_v71.fmt(ent.get("wilson_lcb"), ".4f"),
                ]
            )
        with contextlib.suppress(Exception):
            logger.report_table(
                title="League/PFSP_Pool", series=f"gen_{gen}", iteration=gen, table_plot=rows
            )

    _report_auto_extras(logger, "ppo_pfsp_table", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_ppo_gen_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = _as_int(rec.get("done_generations"))
    if gen is None or gen < 0:
        return False
    if not _event_dedup_check(state, "ppo_gen", str(gen), monotonic_step=gen):
        return False

    logger = task.get_logger()
    diag = rec.get("diag") if isinstance(rec.get("diag"), dict) else {}
    telem = rec.get("telemetry") if isinstance(rec.get("telemetry"), dict) else {}
    consumed: set[str] = set()

    def rep(title: str, series: str, val: Any, mark: str | None = None) -> None:
        if mark:
            consumed.add(mark)
        fval = _as_float(val)
        if fval is not None:
            logger.report_scalar(title, series, fval, iteration=gen)

    # 1. PPO/Losses, Entropy, Lambda, KL, Clipping, Integrity Counts (strictly separated by scale/unit)
    if "policy_loss" in rec:
        rep("PPO/Policy Loss", "policy_loss", rec.get("policy_loss"), "policy_loss")
    for key in ("value_loss", "critic_ce_loss", "critic_hl_loss"):
        if key in rec:
            rep("PPO/Value Loss", key, rec.get(key), key)
    if "entropy" in rec:
        rep("PPO/Entropy", "entropy", rec.get("entropy"), "entropy")
    if "win_choice_prob" in rec:
        rep("PPO/Win Choice Prob", "win_choice_prob", rec.get("win_choice_prob"), "win_choice_prob")
    for key in ("lambda", "lambda_sp", "lambda_lg"):
        if key in rec:
            rep("PPO/GRP Lambda", key, rec.get(key), key)

    for key in ("approx_kl", "ep0_approx_kl", "ep1_approx_kl", "ep0_post_opt_kl"):
        if key in rec:
            rep("PPO/Approx KL", key, rec.get(key), key)
    for key in ("ep0_init_kl", "ep0_pre_opt_kl"):
        if key in rec:
            rep("PPO/On-Policy Exactness KL", key, rec.get(key), key)
    if "ep0_pre_opt_max_abs_dlogp" in rec:
        rep(
            "PPO/On-Policy Max dLogP",
            "ep0_pre_opt_max_abs_dlogp",
            rec.get("ep0_pre_opt_max_abs_dlogp"),
            "ep0_pre_opt_max_abs_dlogp",
        )
    ep0_kl, ep1_kl = _as_float(rec.get("ep0_approx_kl")), _as_float(rec.get("ep1_approx_kl"))
    if ep0_kl is not None and ep1_kl is not None and ep0_kl > 0.0:
        rep("PPO/KL Ratio", "ep1_to_ep0_kl_ratio", ep1_kl / max(ep0_kl, 1e-6))

    for key in (
        "clip_fraction",
        "clip_frac",
        "dual_clip_frac",
        "dual_clip_fraction",
        "clip_hi_frac",
        "clip_lo_frac",
        "ep0_clip_frac",
        "ep1_clip_frac",
    ):
        if key in rec:
            rep("PPO/Clipping", key, rec.get(key), key)
    if "actor_kept_frac" in rec:
        rep("PPO/Actor Kept Frac", "actor_kept_frac", rec.get("actor_kept_frac"), "actor_kept_frac")
    for key in (
        "ep0_pre_opt_gt01_rows",
        "archive_overflow",
        "archive_overflows",
        "nonfinite_skips",
        "cand_cap_overflow_dec",
        "critic_skips",
    ):
        if key in rec:
            rep("PPO/Integrity Counts", key, rec.get(key), key)

    # 2. PPO/Ratio
    for key in ("ratio_min", "ratio_max"):
        if key in rec:
            rep("PPO/Ratio", key, rec.get(key), key)

    # 3. PPO/Per-Action Entropy, Alpha, CRN Beta, Weight & G1 Canaries
    for key in (
        "disc_entropy",
        "call_entropy",
        "riichi_entropy",
        "kan_entropy",
        "ent_disc",
        "ent_call",
        "ent_riichi",
        "ent_kan",
        "entropy_disc",
        "entropy_call",
        "entropy_riichi",
        "entropy_kan",
        "ent_cat_disc",
        "ent_cat_call",
        "ent_cat_riichi",
        "ent_cat_kan",
    ):
        if key in rec:
            rep("PPO/Per-Action Entropy", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Per-Action Entropy", key, diag.get(key), f"diag.{key}")
    for key in (
        "alpha_disc",
        "alpha_call",
        "alpha_riichi",
        "alpha_kan",
        "ent_alpha_disc",
        "ent_alpha_call",
        "ent_alpha_riichi",
        "ent_alpha_kan",
    ):
        if key in rec:
            rep("PPO/Adaptive Entropy Alpha", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Adaptive Entropy Alpha", key, diag.get(key), f"diag.{key}")
    for key in (
        "crn_beta_sp",
        "crn_beta_lg",
        "crn_beta_sp1",
        "crn_beta_lg1",
        "crn_beta_1",
        "crn_beta_3",
    ):
        if key in rec:
            rep("PPO/CRN Shrinkage Beta", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/CRN Shrinkage Beta", key, diag.get(key), f"diag.{key}")
    for key in ("w2d_rms", "w2d_max_rms"):
        if key in rec:
            rep("PPO/Weight RMS Health", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Weight RMS Health", key, diag.get(key), f"diag.{key}")
    for key in ("w2d_enc_l2", "w2d_scorer_l2", "w2d_critic_l2", "w2d_belief_l2"):
        if key in rec:
            rep("PPO/Weight L2 Norms", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Weight L2 Norms", key, diag.get(key), f"diag.{key}")
    if "attnres_q_max_abs" in rec:
        rep(
            "PPO/AttnRes Health",
            "attnres_q_max_abs",
            rec.get("attnres_q_max_abs"),
            "attnres_q_max_abs",
        )
    elif "attnres_q_max_abs" in diag:
        rep(
            "PPO/AttnRes Health",
            "attnres_q_max_abs",
            diag.get("attnres_q_max_abs"),
            "diag.attnres_q_max_abs",
        )
    for key in ("g1_min_head_std", "g1_min_head_mean", "g1_max_head_mean"):
        if key in rec:
            rep("PPO/G1 Health Stats", key, rec.get(key), key)
    if "g1_dead_heads" in rec:
        rep("PPO/G1 Dead Heads", "g1_dead_heads", rec.get("g1_dead_heads"), "g1_dead_heads")
    for key in ("enc_win_cos", "score_net_win_cos"):
        if key in rec:
            rep("PPO/Weight Window Cos", key, rec.get(key), key)
    for key in ("enc_l2_snr", "adamw_l2_snr"):
        if key in rec:
            rep("PPO/Weight L2 SNR", key, rec.get(key), key)
    if "score3_w_norm" in rec:
        rep("PPO/Score3 W Norm", "score3_w_norm", rec.get("score3_w_norm"), "score3_w_norm")
    for key in (
        "disc_anchor_kl",
        "call_anchor_kl",
        "riichi_anchor_kl",
        "disc_anchor_kl_abs",
        "call_anchor_kl_abs",
        "riichi_anchor_kl_abs",
    ):
        if key in diag:
            rep("PPO/Per-Action Anchor KL", key, diag.get(key), f"diag.{key}")

    # 4. PPO/Anchor KL & CHORD (strictly separated by unit/scale)
    for key in (
        "anchor_kl",
        "exact_anchor_kl",
        "anchor_kl_rev",
        "anchor_kl_fwd",
        "anchor_kl_jsd",
        "ema_anchor_kl_rev",
        "exact_ema_kl",
        "bc_anchor_kl_rev",
    ):
        if key in rec:
            rep("PPO/Anchor KL", key, rec.get(key), key)
    if "anchor_kl_abs_mean" in diag:
        rep(
            "PPO/Anchor KL",
            "anchor_kl_abs_mean",
            diag.get("anchor_kl_abs_mean"),
            "diag.anchor_kl_abs_mean",
        )
    for key in ("kl_coef", "kl_loss_coef", "beta_ema", "beta_bc"):
        if key in rec:
            rep("PPO/Anchor KL Coefs", key, rec.get(key), key)
    for key in ("anchor_kl_clip_frac", "anchor_kl_pos_frac"):
        if key in diag:
            rep("PPO/Anchor KL Fracs", key, diag.get(key), f"diag.{key}")
    for key in (
        "exact_anchor_kl_gt01",
        "exact_anchor_kl_gt05",
        "anchor_kl_rev_gt01",
        "anchor_kl_rev_gt05",
    ):
        if key in rec:
            rep("PPO/Anchor KL Tail Frac", key, rec.get(key), key)
    for key in ("exact_anchor_kl_max", "anchor_kl_rev_max", "anchor_kl_jsd_max"):
        if key in rec:
            rep("PPO/Anchor KL Max", key, rec.get(key), key)
    if "anchor_kl_max_abs" in diag:
        rep(
            "PPO/Anchor KL Max",
            "anchor_kl_max_abs",
            diag.get("anchor_kl_max_abs"),
            "diag.anchor_kl_max_abs",
        )

    for key in ("chord_ce", "chord_value_loss"):
        if key in rec:
            rep("PPO/CHORD Losses", key, rec.get(key), key)
    if "chord_coef" in rec:
        rep("PPO/CHORD Coef", "chord_coef", rec.get("chord_coef"), "chord_coef")
    if "chord_grad_norm" in rec:
        rep("PPO/CHORD Grad Norm", "chord_grad_norm", rec.get("chord_grad_norm"), "chord_grad_norm")
    for key in ("chord_skips", "chord_games_skipped"):
        if key in rec:
            rep("PPO/CHORD Skips", key, rec.get(key), key)
    if "chord_games_completed" in rec:
        rep(
            "PPO/CHORD Games",
            "chord_games_completed",
            rec.get("chord_games_completed"),
            "chord_games_completed",
        )

    # 4b. FP8
    fp8 = rec.get("fp8")
    if isinstance(fp8, dict):
        _report_fp8_dict(logger, fp8, gen, consumed, prefix="fp8.")

    # 4c. Live Belief & Privileged Critic (split losses vs quality [0,1] vs tiny bias)
    for key in ("b1_loss", "b2_loss", "b2a_loss", "b2b_loss", "b3_loss", "priv_critic_loss"):
        if key in rec:
            rep("PPO/Belief Losses", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Belief Losses", key, diag.get(key), f"diag.{key}")
    for key in ("b2_tenpai_auroc", "b3_hlgauss_ev", "priv_critic_ev"):
        if key in rec:
            rep("PPO/Belief & PrivCritic Quality", key, rec.get(key), key)
        elif key in diag:
            rep("PPO/Belief & PrivCritic Quality", key, diag.get(key), f"diag.{key}")
    if "priv_critic_bias" in rec:
        rep(
            "PPO/PrivCritic Bias",
            "priv_critic_bias",
            rec.get("priv_critic_bias"),
            "priv_critic_bias",
        )
    elif "priv_critic_bias" in diag:
        rep(
            "PPO/PrivCritic Bias",
            "priv_critic_bias",
            diag.get("priv_critic_bias"),
            "diag.priv_critic_bias",
        )

    # 5. Critic & Advantages (strictly separated: EV vs Bias vs MSE/Utility vs Weights vs Adv Mean/Std vs Extremes)
    # Check BOTH top-level `rec` (emitted by cli_ppo_v71.cpp) and nested `diag`!
    for key in ("critic_ev", "critic_ev_east", "critic_ev_south", "critic_ev_s4"):
        if key in rec:
            rep("Critic/Explained Variance", key, rec.get(key), key)
        elif key in diag:
            rep("Critic/Explained Variance", key, diag.get(key), f"diag.{key}")
    for key in (
        "critic_bias",
        "sp_critic_bias",
        "lg_critic_bias",
        "critic_bias_east",
        "critic_bias_south",
        "critic_bias_s4",
    ):
        if key in rec:
            rep("Critic/Bias", key, rec.get(key), key)
        elif key in diag:
            rep("Critic/Bias", key, diag.get(key), f"diag.{key}")
    for key in ("critic_mse", "pred_u_mean", "pred_u_std", "real_u_mean", "real_u_std"):
        if key in rec:
            rep("Critic/MSE & Utility Scale", key, rec.get(key), key)
        elif key in diag:
            rep("Critic/MSE & Utility Scale", key, diag.get(key), f"diag.{key}")
    pstd, rstd = _as_float(diag.get("pred_u_std")), _as_float(diag.get("real_u_std"))
    if pstd is not None and rstd is not None and rstd > 0.0:
        rep("Critic/MSE & Utility Scale", "pred_to_real_std_ratio", pstd / max(rstd, 1e-6))
    for key in ("critic_w_min", "critic_w_max"):
        if key in rec:
            rep("Critic/Weights", key, rec.get(key), key)

    for key in (
        "adv_mean",
        "adv_std",
        "raw_adv_mean",
        "raw_adv_std",
        "norm_adv_mean",
        "norm_adv_std",
        "sp_adv_mean",
        "sp_adv_std",
        "lg_adv_mean",
        "lg_adv_std",
        "adv_abs_mean",
        "adv_kept_mean",
        "adv_kept_std",
        "adv_frac_pos",
    ):
        if key in rec:
            rep("Advantages/Mean & Std", key, rec.get(key), key)
        elif key in diag:
            rep("Advantages/Mean & Std", key, diag.get(key), f"diag.{key}")
    for key in (
        "adv_min",
        "adv_max",
        "adv_max_abs",
        "adv_skew",
        "norm_adv_min",
        "norm_adv_max",
        "norm_adv_max_abs",
        "norm_adv_skew",
    ):
        if key in diag:
            rep("Advantages/Extremes & Skew", key, diag.get(key), f"diag.{key}")

    # 6. League Rollout (strictly separated: Mean Rank vs D* vs Delta Pt vs Rank Z)
    rk_null = float(state.get("league_rk_null") or 2.50)
    if "league_mean_rank" in rec:
        rep("League/Mean Rank", "league_mean_rank", rec.get("league_mean_rank"), "league_mean_rank")
    if "league_d_star" in rec:
        rep("League/D-Star", "league_d_star", rec.get("league_d_star"), "league_d_star")
    for key in ("league_delta_pt_10d", "league_delta_pt_7d"):
        if key in rec:
            rep("League/Delta Pt", key, rec.get(key), key)
    opp = rec.get("league_opponent")
    if opp == "bc_anchor.safetensors":
        mr = _as_float(rec.get("league_mean_rank"))
        pt10 = _as_float(rec.get("league_delta_pt_10d"))
        rep("League/vs bc_anchor Mean Rank", "mean_rank", mr)
        rep("League/vs bc_anchor D-Star", "d_star", rec.get("league_d_star"))
        rep("League/vs bc_anchor Delta Pt", "delta_pt_10d", pt10)
        ranks = state.setdefault("bc_anchor_ranks", [])
        pts = state.setdefault("bc_anchor_pt10s", [])
        if mr is not None:
            ranks.append(mr)
            del ranks[:-10]
            rep("League/vs bc_anchor Mean Rank", "mean_rank_ma10", sum(ranks) / len(ranks))
        if pt10 is not None:
            pts.append(pt10)
            del pts[:-10]
            rep("League/vs bc_anchor Delta Pt", "delta_pt_10d_ma10", sum(pts) / len(pts))
        pl = rec.get("league_placements")
        if isinstance(pl, list) and len(pl) == 4:
            consumed.add("league_placements")
            hist_pl = state.setdefault("bc_anchor_placements", [])
            hist_pl.append([int(pl[i]) for i in range(4)])
            del hist_pl[:-20]
            cum_pl = state.setdefault("bc_anchor_cum_pl", [0, 0, 0, 0])
            for i in range(4):
                cum_pl[i] = int(cum_pl[i]) + int(pl[i])
            p20 = [sum(row[i] for row in hist_pl) for i in range(4)]
            t20 = sum(p20)
            if t20 > 0:
                rk20 = sum((i + 1) * p20[i] for i in range(4)) / t20
                pt20 = (90.0 * p20[0] + 45.0 * p20[1] - 180.0 * p20[3]) / t20
                rep("League/vs bc_anchor Mean Rank", "mean_rank_pool20", rk20)
                rep("League/vs bc_anchor Delta Pt", "delta_pt_10d_pool20", pt20)
                rep(
                    "League/vs bc_anchor Rank Z",
                    "rank_z_pool20_vs_null",
                    (rk_null - rk20) / math.sqrt(1.25 / t20),
                )
                if p20[3] > 0:
                    rep(
                        "League/vs bc_anchor D-Star",
                        "d_star_pool20",
                        (90.0 * p20[0] + 45.0 * p20[1]) / (15.0 * p20[3]) - 2.0,
                    )
            tc = sum(cum_pl)
            if tc > 0:
                rkc = sum((i + 1) * cum_pl[i] for i in range(4)) / tc
                rep(
                    "League/vs bc_anchor Rank Z",
                    "rank_z_cum_vs_null",
                    (rk_null - rkc) / math.sqrt(1.25 / tc),
                )
                if cum_pl[3] > 0:
                    rep(
                        "League/vs bc_anchor D-Star",
                        "d_star_cum",
                        (90.0 * cum_pl[0] + 45.0 * cum_pl[1]) / (15.0 * cum_pl[3]) - 2.0,
                    )
    elif isinstance(opp, str) and opp:
        rep("League/vs snapshots Mean Rank", "mean_rank", rec.get("league_mean_rank"))
        rep("League/vs snapshots D-Star", "d_star", rec.get("league_d_star"))
        rep("League/vs snapshots Delta Pt", "delta_pt_10d", rec.get("league_delta_pt_10d"))

    # 7. Gameplay (strictly separated: rates [0,1] vs game length vs decisions/game vs scores vs KL)
    for key in (
        "riichi_take_rate",
        "call_take_rate",
        "kan_take_rate",
        "sp_bust_rate",
        "sp_draw_rate",
        "sp_fourth_rate",
        "fuuro_rate",
        "riichi_rate",
    ):
        if key in rec:
            rep("Gameplay/Rates", key, rec.get(key), key)
        elif key in diag:
            rep("Gameplay/Rates", key, diag.get(key), f"diag.{key}")
    for key in ("mean_rounds_per_game", "mean_legal_actions"):
        if key in diag:
            rep("Gameplay/Game Length & Branching", key, diag.get(key), f"diag.{key}")
    if "sp_dec_per_game" in diag:
        rep(
            "Gameplay/Decisions Per Game",
            "sp_dec_per_game",
            diag.get("sp_dec_per_game"),
            "diag.sp_dec_per_game",
        )
    for key in (
        "act_tedashi",
        "act_tsumogiri",
        "act_riichi",
        "act_riichi_declare",
        "act_riichi_discard",
        "act_chi",
        "act_pon",
        "act_kan",
        "act_ron",
        "act_tsumo",
        "act_pass",
    ):
        if key in diag:
            rep("Gameplay/Actions", key, diag.get(key), f"diag.{key}")
    for key in ("sp_first_score_mean", "sp_fourth_score_mean", "sp_score_std"):
        if key in diag:
            rep("Gameplay/Scores", key, diag.get(key), f"diag.{key}")
    for key in (
        "sp_win_rate",
        "sp_tsumo_rate",
        "sp_houjuu_rate",
        "sp_riichi_rate",
        "opp_riichi_call_take_rate",
        "opp_riichi_riichi_take_rate",
        "opp_riichi_tedashi_frac",
    ):
        if key in rec:
            rep("Gameplay/Combat & Defense", key, rec.get(key), key)
        elif key in diag:
            rep("Gameplay/Combat & Defense", key, diag.get(key), f"diag.{key}")
    if "opp_riichi_anchor_kl_abs" in diag:
        rep(
            "Gameplay/Opp Riichi Anchor KL",
            "opp_riichi_anchor_kl_abs",
            diag.get("opp_riichi_anchor_kl_abs"),
            "diag.opp_riichi_anchor_kl_abs",
        )

    # 8. Optimization & Counts (strictly separated: LR vs Grad Norm vs Clip Frac vs Decisions vs Games vs Steps/Pool)
    for key in ("eff_lr", "enc_lr", "scorer_lr", "critic_lr"):
        if key in rec:
            rep("PPO/Learning Rate", key, rec.get(key), key)
    for key in ("grad_norm", "grad_norm_mean", "grad_norm_max"):
        if key in rec:
            rep("PPO/Grad Norm", key, rec.get(key), key)
    if "grad_clip_frac" in rec:
        rep("PPO/Grad Clip Frac", "grad_clip_frac", rec.get("grad_clip_frac"), "grad_clip_frac")
    for key in (
        "grad_norm_mean",
        "grad_norm_enc_mean",
        "grad_norm_actor_mean",
        "grad_norm_critic_mean",
    ):
        if key in rec:
            rep("PPO/Head Grad Norms", key, rec.get(key), key)
    ge, ga, gc = (
        _as_float(rec.get("grad_norm_enc_mean")),
        _as_float(rec.get("grad_norm_actor_mean")),
        _as_float(rec.get("grad_norm_critic_mean")),
    )
    if ga is not None and gc is not None and ga > 0.0:
        rep("PPO/Head Grad Ratios", "critic_to_actor_grad_ratio", gc / ga)
    if ge is not None and ga is not None and ge > 0.0:
        rep("PPO/Head Grad Ratios", "actor_to_enc_grad_ratio", ga / ge)

    for key in (
        "decisions",
        "trainable_decisions",
        "actor_total",
        "actor_kept",
        "league_turns",
        "league_decisions",
        "cand_cap_max_cands",
    ):
        if key in rec:
            rep("PPO/Decision Counts", key, rec.get(key), key)
    for key in ("games", "sp_games", "lg_games"):
        if key in rec:
            rep("PPO/Game Counts", key, rec.get(key), key)
    if "grp_samples" in rec:
        rep("PPO/GRP Samples", "grp_samples", rec.get("grp_samples"), "grp_samples")
    if "critic_steps" in rec:
        rep("PPO/Critic Steps", "critic_steps", rec.get("critic_steps"), "critic_steps")
    if "pfsp_pool_size" in rec:
        rep("PPO/PFSP Pool Size", "pfsp_pool_size", rec.get("pfsp_pool_size"), "pfsp_pool_size")

    # 8b. Phase-5A VRPO / Q-Boosting & Phase-5B Style/Exploiter scalars (scale-separated).
    for key in ("vrpo_q_loss", "vrpo_q_grad_norm"):
        if key in rec:
            rep("PPO/VRPO Q Head", key, rec.get(key), key)
    for key in ("vrpo_blend", "vrpo_adv_std", "vrpo_q_adv_mean"):
        if key in rec:
            rep("PPO/VRPO Advantage", key, rec.get(key), key)
    for key in ("style_reward_mean", "style_dealt_in_rate"):
        if key in rec:
            rep("PPO/Style Shaping", key, rec.get(key), key)

    # 9. Throughput & Timing (from nested `telemetry` or top-level `rec`)
    for key in ("e2e_wall_dec_per_s", "e2e_dec_per_s", "learner_dec_per_s", "rollout_dec_per_s"):
        if key in telem:
            rep("PPO/Throughput (dec/s)", key, telem.get(key), f"telemetry.{key}")
        elif key in rec:
            rep("PPO/Throughput (dec/s)", key, rec.get(key), key)
    for key in (
        "total_ms",
        "rollout_ms",
        "learner_ms",
        "sp_rollout_ms",
        "league_rollout_ms",
        "anchor_kl_ms",
        "adv_ms",
        "diag_ms",
        "ppo_learn_ms",
        "chord_ms",
        "checkpoint_ms",
        "eval_ms",
        "elapsed_ms",
    ):
        if key in telem:
            rep("PPO/Timing (ms)", key, telem.get(key), f"telemetry.{key}")
        elif key in rec:
            rep("PPO/Timing (ms)", key, rec.get(key), key)

    # Auto-discover any unknown numeric scalars in rec / diag / telemetry / fp8
    _report_auto_extras(logger, "ppo_gen", rec, consumed, gen)
    state["current_iter"] = max(int(state.get("current_iter") or 0), gen)
    return True


def _report_perf_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    step = (
        _as_int(rec.get("iteration"))
        or _as_int(rec.get("step"))
        or int(state.get("current_iter") or 0)
    )
    key = f"{step}:{rec.get('name', rec.get('benchmark', ''))}"
    if not _event_dedup_check(state, "perf_result", key):
        return False
    logger = task.get_logger()
    consumed: set[str] = set()
    perf_groups = (
        ("Perf/Throughput (dec/s)", ("e2e_dec_per_s", "rollout_dec_per_s", "learner_dec_per_s")),
        ("Perf/Latency (ms)", ("fwd_ms", "bwd_ms", "step_ms")),
        ("Perf/Compute (TFLOPS)", ("tflops",)),
        ("Perf/Memory BW (GB/s)", ("mem_bw_gbps",)),
        ("Perf/VRAM Peak (MiB)", ("vram_peak_mib",)),
        ("Perf/Spill (B)", ("spill_bytes_max",)),
    )
    for title, keys in perf_groups:
        for k in keys:
            if k in rec:
                consumed.add(k)
                fv = _as_float(rec.get(k))
                if fv is not None:
                    logger.report_scalar(title, k, fv, iteration=step)
    _report_auto_extras(logger, "perf_result", rec, consumed, step)
    state["current_iter"] = max(int(state.get("current_iter") or 0), step)
    return True


def _report_bc_ddp_init_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    logger = task.get_logger()
    step = int(state.get("current_iter") or 0)
    cfg = {k: v for k, v in rec.items() if k != "event"}
    sig = _sha256_json(cfg)
    if state.get("last_ddp_init_sig") == sig:
        return False
    state["last_ddp_init_sig"] = sig
    with contextlib.suppress(Exception):
        task.connect(cfg, name="DDP_Cluster_Config")
    props: dict[str, str] = {}
    for k in ("backend", "world_size", "nccl_version", "global_batch", "minibatch", "grad_accum"):
        if k in cfg and cfg[k] is not None:
            props[f"ddp_{k}"] = str(cfg[k])
    if props:
        with contextlib.suppress(Exception):
            task.set_user_properties(**props)
    logger.report_text(
        f"[bc_ddp_init iter={step}] backend={cfg.get('backend')} world={cfg.get('world_size')} "
        f"nccl={cfg.get('nccl_version')} devices={cfg.get('devices')} "
        f"mb={cfg.get('minibatch')} ga={cfg.get('grad_accum')} global_batch={cfg.get('global_batch')}",
        level=20,
        print_console=False,
    )
    return True


def _report_cluster_gpu_stats_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    """Report multi-GPU (e.g. 4x H100) + host + Slurm telemetry on unit-separated charts."""
    logger = task.get_logger()
    step = _as_int(rec.get("opt_step"))
    if step is None:
        step = int(state.get("current_iter") or 0)
    reported = False

    def rep(title: str, series: str, val: Any) -> None:
        nonlocal reported
        fv = _as_float(val)
        if fv is not None:
            logger.report_scalar(title, series, fv, iteration=step)
            reported = True

    gpus = rec.get("gpus")
    table_rows = [
        [
            "GPU",
            "Util %",
            "Mem %",
            "VRAM (MiB)",
            "Power (W)",
            "Temp (C)",
            "SM MHz",
            "Mem MHz",
            "PCIe",
            "Throttle",
        ]
    ]
    if isinstance(gpus, list) and gpus:
        for g in gpus:
            if not isinstance(g, dict):
                continue
            idx = int(g.get("index", 0))
            lbl = f"gpu{idx}"
            rep("System/H100 Util (%)", f"{lbl}_sm_pct", g.get("util_pct"))
            rep("System/H100 Mem Util (%)", f"{lbl}_mem_pct", g.get("mem_util_pct"))
            rep("System/H100 VRAM Used (MiB)", f"{lbl}_vram_mib", g.get("mem_used_mib"))
            rep("System/H100 Power per GPU (W)", f"{lbl}_power_w", g.get("power_w"))
            rep("System/H100 Temp (C)", f"{lbl}_temp_c", g.get("temp_c"))
            rep("System/H100 SM Clocks (MHz)", f"{lbl}_sm_mhz", g.get("sm_clk_mhz"))
            rep("System/H100 Mem Clocks (MHz)", f"{lbl}_mem_mhz", g.get("mem_clk_mhz"))
            table_rows.append(
                [
                    lbl,
                    f"{float(g.get('util_pct') or 0.0):.0f}",
                    f"{float(g.get('mem_util_pct') or 0.0):.0f}",
                    f"{float(g.get('mem_used_mib') or 0.0):.0f}/{float(g.get('mem_total_mib') or 0.0):.0f}",
                    f"{float(g.get('power_w') or 0.0):.1f}/{float(g.get('power_limit_w') or 0.0):.0f}",
                    f"{float(g.get('temp_c') or 0.0):.0f}",
                    f"{float(g.get('sm_clk_mhz') or 0.0):.0f}",
                    f"{float(g.get('mem_clk_mhz') or 0.0):.0f}",
                    f"G{g.get('pcie_gen', '?')}x{g.get('pcie_width', '?')}",
                    str(g.get("throttle_hex") or "0x0"),
                ]
            )
        if len(table_rows) > 1:
            logger.report_table(
                title="System/H100 Live Telemetry",
                series="per_gpu",
                iteration=step,
                table_plot=table_rows,
            )

    # Aggregate 4-GPU summaries (unit-separated charts!)
    rep("System/H100 Util (%)", "mean_sm_pct", rec.get("mean_util_pct"))
    rep("System/H100 Util (%)", "min_sm_pct", rec.get("min_util_pct"))
    rep("System/H100 Mem Util (%)", "mean_mem_pct", rec.get("mean_mem_util_pct"))
    rep("System/H100 Power per GPU (W)", "mean_power_w", rec.get("mean_power_w"))
    rep("System/H100 Power per GPU (W)", "max_power_w", rec.get("max_power_w"))
    rep("System/H100 Total Power (W)", "total_power_w", rec.get("total_power_w"))
    rep("System/H100 Temp (C)", "max_temp_c", rec.get("max_temp_c"))
    rep("System/H100 SM Clocks (MHz)", "mean_sm_mhz", rec.get("mean_sm_clk_mhz"))
    rep("System/H100 SM Clocks (MHz)", "min_sm_mhz", rec.get("min_sm_clk_mhz"))
    rep("System/H100 VRAM Used (MiB)", "max_vram_mib", rec.get("max_vram_mib"))
    rep("System/H100 Throttle & Liveness", "throttle_any", rec.get("throttle_any"))
    rep(
        "System/H100 Throttle & Liveness", "pwr_cap_throttle_gpus", rec.get("pwr_cap_throttle_gpus")
    )
    rep("System/H100 Throttle & Liveness", "therm_throttle_gpus", rec.get("therm_throttle_gpus"))
    rep("System/H100 Throttle & Liveness", "pid_alive", rec.get("pid_alive"))
    rep("System/H100 Throttle & Liveness", "slurm_running", rec.get("slurm_running"))
    rep("System/Host CPU Load", "load_1m", rec.get("load_1m"))
    rep("System/Host CPU Load", "load_5m", rec.get("load_5m"))
    rep("System/Host Memory (GiB)", "hydra3_rss_gib", rec.get("hydra3_rss_gib"))
    rep("System/Host Memory (GiB)", "ram_used_gib", rec.get("ram_used_gib"))
    rep("System/Host NVMe (%)", "nvme_used_pct", rec.get("nvme_used_pct"))
    rep("System/Slurm Runtime (h)", "elapsed_h", rec.get("slurm_elapsed_h"))
    rep("System/Slurm Runtime (h)", "remaining_h", rec.get("slurm_remaining_h"))
    rep("System/Slurm Runtime (h)", "ssh_cert_hours_left", rec.get("ssh_cert_hours_left"))
    rep("System/Slurm Budget (SU)", "est_su_burned", rec.get("est_su_burned"))
    rep("System/Runtime (s)", "elapsed_s", rec.get("elapsed_s"))
    return reported


def _report_g4_gpu_stats_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    logger = task.get_logger()
    step = int(state.get("current_iter") or 0)
    field_map = (
        ("gpu_util_pct", "System/GPU Util (%)", "util_pct"),
        ("mem_used_mib", "System/GPU VRAM Used (MiB)", "vram_mib"),
        ("mem_total_mib", "System/GPU VRAM Total (MiB)", "vram_total_mib"),
        ("temp_c", "System/GPU Temp (C)", "temp_c"),
        ("power_w", "System/GPU Power (W)", "power_w"),
        ("pid_alive", "System/GPU Liveness", "pid_alive"),
    )
    reported = False
    for src_key, title, series in field_map:
        fv = _as_float(rec.get(src_key))
        if fv is not None:
            logger.report_scalar(title, series, fv, iteration=step)
            reported = True
    mem_used = _as_float(rec.get("mem_used_mib"))
    mem_tot = _as_float(rec.get("mem_total_mib"))
    if mem_used is not None and mem_tot is not None and mem_tot > 0.0:
        logger.report_scalar(
            "System/GPU Util (%)", "vram_util_pct", 100.0 * mem_used / mem_tot, iteration=step
        )
        reported = True
    elapsed = _as_float(rec.get("elapsed_s"))
    if elapsed is not None:
        logger.report_scalar("System/Runtime (s)", "elapsed_s", elapsed, iteration=step)
        reported = True
    return reported


def _report_checkpoint_synced_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    logger = task.get_logger()
    step = int(state.get("current_iter") or 0)
    rel_path = str(rec.get("rel_path") or rec.get("path") or "")
    local_path = str(rec.get("local_path") or "")
    sha256 = str(rec.get("sha256") or "")
    size_mib = _as_float(rec.get("size_mib"))
    if size_mib is not None:
        logger.report_scalar(
            "System/Checkpoints (MiB)", "synced_size_mib", size_mib, iteration=step
        )
    synced = state.setdefault("synced_checkpoints", [])
    if isinstance(synced, list):
        synced.append(
            {
                "iter": step,
                "rel_path": rel_path,
                "local_path": local_path,
                "size_mib": size_mib if size_mib is not None else 0.0,
                "sha256": sha256,
            }
        )
        rows = [["Iter", "Checkpoint", "Size (MiB)", "SHA-256 (16)", "Local Mirror Path"]]
        for item in synced[-32:]:
            rows.append(
                [
                    str(item.get("iter", 0)),
                    str(item.get("rel_path", "")),
                    f"{float(item.get('size_mib', 0.0)):.2f}",
                    str(item.get("sha256", ""))[:16],
                    str(item.get("local_path", "")),
                ]
            )
        table_series = str(rec.get("source") or "remote_to_local")
        logger.report_table(
            title="Checkpoints/Mirrored", series=table_series, iteration=step, table_plot=rows
        )
    logger.report_text(
        f"[CKPT SYNCED iter={step}] {rel_path} ({size_mib if size_mib is not None else 0.0:.2f} MiB, "
        f"sha256={sha256[:16]}) -> {local_path}",
        level=20,
        print_console=False,
    )
    return True


def _report_mortal_v4_eval_event(task: Any, rec: dict[str, Any], state: dict[str, Any]) -> bool:
    """Report external held-out 1v3 rotated duplicate-wall Mortal-v4 gauntlet metrics."""
    gen = _as_int(rec.get("generation"))
    if gen is None:
        gen = int(state.get("current_iter") or 0)
    if not _event_dedup_check(state, "mortal_v4_eval", str(gen)):
        return False

    logger = task.get_logger()
    nh = _as_int(rec.get("n_hanchans")) or _as_int(rec.get("hanchans")) or 2048
    tag = f"Eval Mortal-v4 ({nh}g)"

    def rep(title: str, series: str, val: Any, scale: float = 1.0) -> None:
        fv = _as_float(val)
        if fv is not None:
            logger.report_scalar(title, series, fv * scale, iteration=gen)

    # Strictly unit-separated charts so y-axes stay crisp.
    rep(f"{tag}/Mean Rank", "mean_rank", rec.get("mean_rank"))
    mr_ci = rec.get("mean_rank_ci95")
    if isinstance(mr_ci, list) and len(mr_ci) == 2:
        rep(f"{tag}/Mean Rank", "ci95_lo", mr_ci[0])
        rep(f"{tag}/Mean Rank", "ci95_hi", mr_ci[1])
    rep(f"{tag}/Mean Rank", "parity_2.50", 2.50)

    rep(f"{tag}/Phoenix D* (Dan)", "d_star_phoenix", rec.get("stable_rank_phoenix"))
    d_ci = rec.get("d_star_ci95")
    if isinstance(d_ci, list) and len(d_ci) == 2:
        rep(f"{tag}/Phoenix D* (Dan)", "ci95_lo", d_ci[0])
        rep(f"{tag}/Phoenix D* (Dan)", "ci95_hi", d_ci[1])
    rep(f"{tag}/Phoenix D* (Dan)", "parity_7.0d", 7.0)

    rep(f"{tag}/Delta Pt (7d 9d 10d)", "delta_pt_7d", rec.get("delta_pt_7d"))
    rep(f"{tag}/Delta Pt (7d 9d 10d)", "delta_pt_9d", rec.get("delta_pt_9d"))
    rep(f"{tag}/Delta Pt (7d 9d 10d)", "delta_pt_10d", rec.get("delta_pt_10d"))

    rep(f"{tag}/Rank Distribution (%)", "p1_pct", rec.get("p1"), 100.0)
    rep(f"{tag}/Rank Distribution (%)", "p2_pct", rec.get("p2"), 100.0)
    rep(f"{tag}/Rank Distribution (%)", "p3_pct", rec.get("p3"), 100.0)
    rep(f"{tag}/Rank Distribution (%)", "p4_pct", rec.get("p4"), 100.0)

    rep(f"{tag}/Style Rates (%)", "agari_pct", rec.get("agari_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "houjuu_pct", rec.get("houjuu_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "riichi_pct", rec.get("riichi_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "fuuro_pct", rec.get("fuuro_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "dama_agari_pct", rec.get("dama_agari_rate"), 100.0)
    rep(f"{tag}/Style Rates (%)", "ryukyoku_pct", rec.get("ryukyoku_rate"), 100.0)

    rep(f"{tag}/Wall Time (s)", "wall_sec", rec.get("wall_sec"))

    hist = state.setdefault("mortal_v4_eval_history", [])
    if isinstance(hist, list):
        hist.append(
            {
                "gen": gen,
                "mean_rank": _as_float(rec.get("mean_rank")),
                "d_star": _as_float(rec.get("stable_rank_phoenix")),
                "pt7": _as_float(rec.get("delta_pt_7d")),
                "pt10": _as_float(rec.get("delta_pt_10d")),
                "p1": _as_float(rec.get("p1")),
                "p4": _as_float(rec.get("p4")),
                "agari": _as_float(rec.get("agari_rate")),
                "houjuu": _as_float(rec.get("houjuu_rate")),
                "riichi": _as_float(rec.get("riichi_rate")),
                "fuuro": _as_float(rec.get("fuuro_rate")),
            }
        )
        rows = [
            [
                "Gen",
                "Mean Rank",
                "D* (Dan)",
                "7d Pt",
                "10d Pt",
                "1st %",
                "4th %",
                "Agari %",
                "Houjuu %",
                "Riichi %",
                "Fuuro %",
            ]
        ]
        for h in hist[-40:]:
            rows.append(
                [
                    str(h["gen"]),
                    f"{h['mean_rank']:.4f}" if h["mean_rank"] is not None else "n/a",
                    f"{h['d_star']:.3f}" if h["d_star"] is not None else "n/a",
                    f"{h['pt7']:+.2f}" if h["pt7"] is not None else "n/a",
                    f"{h['pt10']:+.2f}" if h["pt10"] is not None else "n/a",
                    f"{100.0 * h['p1']:.2f}" if h["p1"] is not None else "n/a",
                    f"{100.0 * h['p4']:.2f}" if h["p4"] is not None else "n/a",
                    f"{100.0 * h['agari']:.2f}" if h["agari"] is not None else "n/a",
                    f"{100.0 * h['houjuu']:.2f}" if h["houjuu"] is not None else "n/a",
                    f"{100.0 * h['riichi']:.2f}" if h["riichi"] is not None else "n/a",
                    f"{100.0 * h['fuuro']:.2f}" if h["fuuro"] is not None else "n/a",
                ]
            )
        logger.report_table(
            title=f"{tag}/Scoreboard",
            series="vs_3x_mortal_v4_best",
            iteration=gen,
            table_plot=rows,
        )
    return True


def _poll_system_metrics(
    task: Any, iteration: int, elapsed_s: float, *, include_local_gpu: bool = True
) -> None:
    """Report System/GPU split by unit against iteration=current_step_or_gen."""
    logger = task.get_logger()
    logger.report_scalar("System/Runtime (s)", "elapsed_s", float(elapsed_s), iteration=iteration)
    if not include_local_gpu:
        return
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ],
        timeout=5.0,
    )
    first = out.splitlines()[0] if out else ""
    parts = [p.strip() for p in first.split(",")]
    if len(parts) == 6:
        specs = (
            ("System/GPU Util (%)", "util_pct"),
            ("System/GPU VRAM Used (MiB)", "vram_mib"),
            ("System/GPU Power (W)", "power_w"),
            ("System/GPU Temp (C)", "temp_c"),
            ("System/GPU Clocks (MHz)", "sm_clk_mhz"),
            ("System/GPU Clocks (MHz)", "mem_clk_mhz"),
        )
        for (title, lbl), raw in zip(specs, parts, strict=True):
            fv = _as_float(raw)
            if fv is not None:
                logger.report_scalar(title, lbl, fv, iteration=iteration)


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
        while not _STOP:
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
        while not _STOP:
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

    if not args.once and _STOP:
        # Leave ClearML task status in_progress across local tailer reloads.
        os._exit(0)
    return 0


def _cmd_log_gauntlet(args: argparse.Namespace) -> int:
    report_path = Path(args.report_json)
    report = _load_json_file(report_path)
    if report is None:
        raise FileNotFoundError(f"Gauntlet report JSON not found or invalid: {report_path}")
    sym_report = _load_json_file(args.symmetry_json) if args.symmetry_json else None
    legacy_report = _load_json_file(args.legacy_json) if args.legacy_json else None
    manifest = _load_json_file(args.manifest_file)
    diff_file = Path(args.diff_file) if args.diff_file else None
    repo_dir = Path(args.repo_dir)
    state_path = Path(args.state_path) if args.state_path else None
    state = _load_state(state_path)

    project = args.project or DEFAULT_PROJECTS["gauntlet"]
    task_name = args.task_name or f"gauntlet-{report_path.stem}"
    it = int(args.iteration)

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
        task_type="testing",
    )
    try:
        logger = task.get_logger()
        cfg = {
            "candidate": report.get("candidate", ""),
            "opponent": report.get("opponent", ""),
            "blocks": report.get("wall_blocks")
            or report.get("n_blocks")
            or (int(report.get("n_hanchans", 0)) // 4),
            "n_hanchans": report.get("n_hanchans") or report.get("completed_hanchan", 0),
            "tier": args.tier,
            "report_path": str(report_path),
        }
        task.connect(cfg, name="Gauntlet_Config")
        task.connect_configuration(report, name="gauntlet_report_raw")

        _apply_provenance(
            task,
            report,
            diff_file=diff_file,
            manifest=manifest,
            repo_dir=repo_dir,
            entry_point=args.entry_point or "gauntlet_mortal_v4.py",
            iteration=it,
            phase_idx=0,
            state=state,
        )

        rec = dict(report)
        rec.setdefault("event", "gauntlet_result")
        rec["generation"] = it
        if args.tier:
            rec["tier"] = args.tier
        _report_eval_event(task, rec, state)

        # Summary comparison table (including legacy baseline and Gate-0 symmetry if supplied)
        summary_rows = [
            [
                "Run",
                "Hanchans",
                "Mean Rank",
                "D* Phoenix",
                "D* CI95",
                "Delta Pt10d",
                "Cons Err",
                "Illegal Err",
            ]
        ]
        summary_rows.append(
            [
                "Candidate",
                str(report.get("n_hanchans") or report.get("completed_hanchan") or "n/a"),
                audit_v71.fmt(report.get("mean_rank") or report.get("candidate_mean_rank"), ".4f"),
                audit_v71.fmt(
                    report.get("stable_rank_phoenix") or report.get("d_star_phoenix"), ".4f"
                ),
                str(report.get("d_star_ci95") or report.get("d_star_ci_95") or "n/a"),
                audit_v71.fmt(report.get("delta_pt_10d"), "+.3f"),
                str(report.get("score_conservation_errors", "n/a")),
                str(
                    report.get("illegal_reaction_count", report.get("invalid_action_errors", "n/a"))
                ),
            ]
        )
        if legacy_report:
            summary_rows.append(
                [
                    "Legacy Baseline",
                    str(
                        legacy_report.get("n_hanchans")
                        or legacy_report.get("completed_hanchan")
                        or "n/a"
                    ),
                    audit_v71.fmt(
                        legacy_report.get("mean_rank") or legacy_report.get("candidate_mean_rank"),
                        ".4f",
                    ),
                    audit_v71.fmt(
                        legacy_report.get("stable_rank_phoenix")
                        or legacy_report.get("d_star_phoenix"),
                        ".4f",
                    ),
                    str(
                        legacy_report.get("d_star_ci95")
                        or legacy_report.get("d_star_ci_95")
                        or "n/a"
                    ),
                    audit_v71.fmt(legacy_report.get("delta_pt_10d"), "+.3f"),
                    str(legacy_report.get("score_conservation_errors", "n/a")),
                    str(
                        legacy_report.get(
                            "illegal_reaction_count",
                            legacy_report.get("invalid_action_errors", "n/a"),
                        )
                    ),
                ]
            )
        if sym_report:
            summary_rows.append(
                [
                    "Gate-0 Symmetry",
                    str(
                        sym_report.get("n_hanchans") or sym_report.get("completed_hanchan") or "n/a"
                    ),
                    audit_v71.fmt(
                        sym_report.get("mean_rank") or sym_report.get("candidate_mean_rank"), ".4f"
                    ),
                    audit_v71.fmt(
                        sym_report.get("stable_rank_phoenix") or sym_report.get("d_star_phoenix"),
                        ".4f",
                    ),
                    str(sym_report.get("d_star_ci95") or sym_report.get("d_star_ci_95") or "n/a"),
                    audit_v71.fmt(sym_report.get("delta_pt_10d"), "+.3f"),
                    str(sym_report.get("score_conservation_errors", "n/a")),
                    str(
                        sym_report.get(
                            "illegal_reaction_count", sym_report.get("invalid_action_errors", "n/a")
                        )
                    ),
                ]
            )
        logger.report_table(
            title="Gauntlet/Summary", series="results", iteration=it, table_plot=summary_rows
        )

        task.upload_artifact(name="gauntlet_report_json", artifact_object=str(report_path))
        if args.symmetry_json and Path(args.symmetry_json).exists():
            task.upload_artifact(
                name="gate0_symmetry_json", artifact_object=str(args.symmetry_json)
            )
        if args.legacy_json and Path(args.legacy_json).exists():
            task.upload_artifact(name="legacy_baseline_json", artifact_object=str(args.legacy_json))

        if args.val_json:
            gate_b = audit_v71.evaluate_gate_b(args.val_json, report, legacy_report)
            logger.report_table(
                title="Gate/Gate_B_Handoff",
                series=gate_b["status"],
                iteration=it,
                table_plot=gate_b["table_rows"],
            )
            task.upload_artifact(name="gate_b_result", artifact_object=gate_b)

        _save_state(state_path, state)
        task.flush(wait_for_uploads=True)
    finally:
        task.close()
    return 0


def _cmd_log_perf(args: argparse.Namespace) -> int:
    report_path = Path(args.report_json)
    report = _load_json_file(report_path)
    if report is None:
        raise FileNotFoundError(f"Perf report JSON not found or invalid: {report_path}")
    baseline = _load_json_file(args.baseline_json) if args.baseline_json else None
    spill = _load_json_file(args.spill_json) if args.spill_json else None
    manifest = _load_json_file(args.manifest_file)
    diff_file = Path(args.diff_file) if args.diff_file else None
    repo_dir = Path(args.repo_dir)
    state_path = Path(args.state_path) if args.state_path else None
    state = _load_state(state_path)

    project = args.project or DEFAULT_PROJECTS["perf"]
    task_name = args.task_name or f"perf-{report_path.stem}"
    it = int(args.iteration)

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
        task_type="testing",
    )
    try:
        logger = task.get_logger()
        task.connect_configuration(report, name="perf_report_raw")
        _apply_provenance(
            task,
            report,
            diff_file=diff_file,
            manifest=manifest,
            repo_dir=repo_dir,
            entry_point=args.entry_point or "hydra3 bench",
            iteration=it,
            phase_idx=0,
            state=state,
        )

        # Log numeric scalars (grouped by metric name so units never collide) + baseline comparison table
        comp_rows = [["Metric", "Current", "Baseline", "Speedup / Ratio"]]
        for key, val in sorted(report.items()):
            fv = _as_float(val)
            if fv is not None:
                logger.report_scalar(f"Perf/{key}", key, fv, iteration=it)
                bv = _as_float(baseline.get(key)) if baseline else None
                ratio_s = f"{fv / bv:.3f}x" if (bv is not None and abs(bv) > 1e-12) else "n/a"
                comp_rows.append(
                    [key, f"{fv:.4g}", f"{bv:.4g}" if bv is not None else "n/a", ratio_s]
                )
            elif isinstance(val, dict):
                for sk, sv in sorted(val.items()):
                    sfv = _as_float(sv)
                    if sfv is not None:
                        logger.report_scalar(f"Perf/{sk}", key, sfv, iteration=it)
                        b_sub = baseline.get(key) if isinstance(baseline, dict) else None
                        sbv = _as_float(b_sub.get(sk)) if isinstance(b_sub, dict) else None
                        ratio_s = (
                            f"{sfv / sbv:.3f}x" if (sbv is not None and abs(sbv) > 1e-12) else "n/a"
                        )
                        comp_rows.append(
                            [
                                f"{key}.{sk}",
                                f"{sfv:.4g}",
                                f"{sbv:.4g}" if sbv is not None else "n/a",
                                ratio_s,
                            ]
                        )
        if len(comp_rows) > 1:
            logger.report_table(
                title="Perf/Comparison", series="vs_baseline", iteration=it, table_plot=comp_rows
            )

        # Optional kernel spill / register resource table
        if spill:
            kernels = spill.get("kernels") if isinstance(spill.get("kernels"), list) else None
            if kernels:
                krows = [["Kernel", "Arch", "Regs", "Stack (B)", "Local (B)", "Smem (B)"]]
                max_stack = 0
                for k in kernels:
                    if not isinstance(k, dict):
                        continue
                    stk = int(k.get("stack", k.get("stack_bytes", 0)) or 0)
                    max_stack = max(max_stack, stk)
                    krows.append(
                        [
                            str(k.get("name", "")),
                            str(k.get("arch", "")),
                            str(k.get("regs", k.get("registers", ""))),
                            str(stk),
                            str(k.get("local", k.get("local_bytes", 0))),
                            str(k.get("smem", k.get("smem_bytes", 0))),
                        ]
                    )
                logger.report_scalar(
                    "Perf/Spill", "max_stack_bytes", float(max_stack), iteration=it
                )
                logger.report_table(
                    title="Perf/Kernel_Resources",
                    series="cuobjdump",
                    iteration=it,
                    table_plot=krows,
                )
            task.upload_artifact(name="spill_report_json", artifact_object=str(args.spill_json))

        task.upload_artifact(name="perf_report_json", artifact_object=str(report_path))
        if args.baseline_json and Path(args.baseline_json).exists():
            task.upload_artifact(name="perf_baseline_json", artifact_object=str(args.baseline_json))
        for idx, extra_p in enumerate(args.extra_artifacts or []):
            ep = Path(extra_p)
            if ep.exists():
                task.upload_artifact(
                    name=f"perf_extra_{idx:02d}_{ep.stem}", artifact_object=str(ep)
                )

        _save_state(state_path, state)
        task.flush(wait_for_uploads=True)
    finally:
        task.close()
    return 0


def _cmd_log_gate(args: argparse.Namespace) -> int:
    gate = args.gate.upper()
    if gate == "A":
        if not args.log_path:
            raise ValueError("log-gate --gate A requires --log-path")
        res = audit_v71.evaluate_gate_a(args.log_path)
        default_proj = DEFAULT_PROJECTS["bc"]
    elif gate == "B":
        if not args.val_json and not args.gauntlet_json:
            raise ValueError("log-gate --gate B requires --val-json and/or --gauntlet-json")
        res = audit_v71.evaluate_gate_b(
            args.val_json or None, args.gauntlet_json or None, args.legacy_json or None
        )
        default_proj = DEFAULT_PROJECTS["gauntlet"]
    elif gate == "C":
        if not args.log_path:
            raise ValueError("log-gate --gate C requires --log-path")
        s1 = {"val_ce": args.stage1_val_ce} if args.stage1_val_ce is not None else None
        res = audit_v71.evaluate_gate_c(args.log_path, stage1_baselines=s1)
        default_proj = DEFAULT_PROJECTS["ppo"]
    else:
        raise ValueError(f"Unsupported gate: {gate}")

    state_path = Path(args.state_path) if args.state_path else None
    state = _load_state(state_path)
    repo_dir = Path(args.repo_dir)
    project = args.project or default_proj
    task_name = args.task_name or f"gate-{gate}"
    it = int(args.iteration)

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
        task_type="testing",
    )
    try:
        logger = task.get_logger()
        summary = res["summary"]
        logger.report_scalar(
            f"Gate/Gate_{gate}_Status", "passed", 1.0 if res["passed"] else 0.0, iteration=it
        )
        logger.report_scalar(
            f"Gate/Gate_{gate}_Counts", "fail_count", float(summary["fail"]), iteration=it
        )
        logger.report_scalar(
            f"Gate/Gate_{gate}_Counts", "warn_count", float(summary["warn"]), iteration=it
        )
        logger.report_scalar(
            f"Gate/Gate_{gate}_Counts", "missing_count", float(summary["missing"]), iteration=it
        )
        logger.report_table(
            title=f"Gate/Gate_{gate}_Checklist",
            series=res["status"],
            iteration=it,
            table_plot=res["table_rows"],
        )
        logger.report_text(
            f"[GATE {gate} iter={it}] status={res['status']} pass={summary['pass']} warn={summary['warn']} "
            f"fail={summary['fail']} missing={summary['missing']}",
            level=20 if res["passed"] else 40,
            print_console=False,
        )
        task.upload_artifact(name=f"gate_{gate.lower()}_report", artifact_object=res)
        _save_state(state_path, state)
        task.flush(wait_for_uploads=True)
    finally:
        task.close()
    return 0


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--project", default="", help="ClearML project name (e.g. Hydra3/v7.1-PPO)")
    p.add_argument("--task-name", default="", help="ClearML task name")
    p.add_argument(
        "--task-id", default="", help="Optional existing ClearML task ID to attach/resume"
    )
    p.add_argument(
        "--tags", default="", help="Comma-separated ClearML tags (e.g. v7.1,phase0,fp32,rtx5070)"
    )
    p.add_argument(
        "--parent-task-id", default="", help="Parent ClearML task ID for experiment lineage"
    )
    p.add_argument(
        "--hypothesis",
        default="",
        help="Short experiment hypothesis recorded as property & comment",
    )
    p.add_argument("--state-path", default="", help="Path to persistent ClearML JSON state file")
    p.add_argument("--diff-file", default="", help="Path to launch-captured git diff file")
    p.add_argument(
        "--manifest-file", default="", help="Path to launch-captured provenance manifest JSON"
    )
    p.add_argument(
        "--repo-dir", default=str(DEFAULT_REPO_DIR), help="Hydra3 git repository directory"
    )
    p.add_argument("--entry-point", default="", help="Entry-point script name for Task.set_script")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hydra3_clearml.py",
        description="Unified ClearML-to-the-Max logger for Hydra3 v7.1 (BC, PPO, Gauntlet, Perf, Gates)",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_tail = sub.add_parser(
        "tail", help="Stream a BC/PPO/eval JSONL log live (or --once backfill) into ClearML"
    )
    _add_common_args(p_tail)
    p_tail.add_argument("--log-path", required=True, help="Path to JSONL train/eval log")
    p_tail.add_argument(
        "--mode",
        default="auto",
        choices=("auto", "bc", "ppo", "eval"),
        help="Log mode for default project routing",
    )
    p_tail.add_argument(
        "--once", action="store_true", help="Backfill current log to EOF, flush, and exit"
    )
    p_tail.add_argument(
        "--poll-secs", type=float, default=2.0, help="Tail poll interval in seconds"
    )
    p_tail.add_argument(
        "--sys-poll-secs", type=float, default=15.0, help="GPU/system poll interval in seconds"
    )
    p_tail.add_argument(
        "--flush-secs", type=float, default=10.0, help="ClearML flush interval in seconds"
    )
    p_tail.add_argument(
        "--no-local-gpu",
        action="store_true",
        help="Disable local nvidia-smi polling (use when mirroring remote G4 runs that emit g4_gpu_stats)",
    )
    p_tail.set_defaults(func=_cmd_tail)

    p_g = sub.add_parser(
        "log-gauntlet", help="Log a saved gauntlet JSON report to Hydra3/v7.1-Gauntlet"
    )
    _add_common_args(p_g)
    p_g.add_argument("--report-json", required=True, help="Path to saved gauntlet metrics JSON")
    p_g.add_argument("--symmetry-json", default="", help="Optional Gate-0 symmetry JSON report")
    p_g.add_argument(
        "--legacy-json", default="", help="Optional legacy baseline gauntlet JSON report"
    )
    p_g.add_argument(
        "--val-json", default="", help="Optional Houou 2026 val JSON/JSONL to also log Gate B table"
    )
    p_g.add_argument(
        "--tier",
        default="mortal_v4",
        help="Evaluation tier label (mortal_v4, tier_b_holdout, symmetry)",
    )
    p_g.add_argument(
        "--iteration", type=int, default=0, help="Iteration index for logged scalars/tables"
    )
    p_g.set_defaults(func=_cmd_log_gauntlet)

    p_p = sub.add_parser(
        "log-perf", help="Log Phase 6 RTX 5070 roofline/benchmark/spill results to Hydra3/v7.1-Perf"
    )
    _add_common_args(p_p)
    p_p.add_argument("--report-json", required=True, help="Path to benchmark/roofline JSON report")
    p_p.add_argument(
        "--baseline-json",
        default="",
        help="Optional baseline benchmark JSON for speedup comparison",
    )
    p_p.add_argument(
        "--spill-json", default="", help="Optional cuobjdump spill/register resource JSON"
    )
    p_p.add_argument(
        "--extra-artifacts",
        nargs="*",
        default=[],
        help="Additional files (nsys/ncu summaries) to upload",
    )
    p_p.add_argument(
        "--iteration", type=int, default=0, help="Iteration index for logged scalars/tables"
    )
    p_p.set_defaults(func=_cmd_log_perf)

    p_gate = sub.add_parser(
        "log-gate", help="Log Gate A / B / C pass-fail checklist table & artifact to ClearML"
    )
    _add_common_args(p_gate)
    p_gate.add_argument(
        "--gate",
        required=True,
        choices=("A", "B", "C", "a", "b", "c"),
        help="Gate to evaluate (A, B, or C)",
    )
    p_gate.add_argument(
        "--log-path", default="", help="JSONL training log path (required for Gate A & Gate C)"
    )
    p_gate.add_argument("--val-json", default="", help="Houou 2026 val JSON/JSONL path (Gate B)")
    p_gate.add_argument("--gauntlet-json", default="", help="Mortal-v4 gauntlet JSON path (Gate B)")
    p_gate.add_argument(
        "--legacy-json", default="", help="Optional legacy gauntlet JSON path (Gate B)"
    )
    p_gate.add_argument(
        "--stage1-val-ce",
        type=float,
        default=None,
        help="Optional Stage-1 baseline val_ce override (Gate C)",
    )
    p_gate.add_argument(
        "--iteration", type=int, default=0, help="Iteration index for gate scalars/table"
    )
    p_gate.set_defaults(func=_cmd_log_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
