"""ClearML task lifecycle, state persistence, provenance, and phase-diff helpers."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_MONITORING_DIR = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _MONITORING_DIR.parent.parent / "scripts"
for _p in (str(_MONITORING_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common.jsonl_io import as_float as _common_as_float  # noqa: E402

SCRIPT_DIR = _MONITORING_DIR
DEFAULT_REPO_DIR = Path(os.environ.get("HYDRA3_REPO_DIR", str(_SCRIPTS_DIR.parent)))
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
    return _common_as_float(val)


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
