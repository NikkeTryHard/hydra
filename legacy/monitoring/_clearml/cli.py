"""ClearML standalone CLI subcommands (`log-gauntlet`, `log-perf`, `log-gate`) & parser."""

from __future__ import annotations

import argparse
from pathlib import Path

import audit_v71

from .charts_eval_bc import _report_eval_event
from .lifecycle import (
    DEFAULT_PROJECTS,
    DEFAULT_REPO_DIR,
    _apply_provenance,
    _as_float,
    _load_json_file,
    _load_state,
    _open_or_resume_task,
    _parse_tags,
    _save_state,
)
from .tailer import _cmd_tail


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
