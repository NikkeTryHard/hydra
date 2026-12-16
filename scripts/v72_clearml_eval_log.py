#!/usr/bin/env python3
"""Log Hydra3 v7.2 eval-v72 JSON benchmarks to ClearML with unit-isolated charts & alerts.

Logs RiichiDev Plackett-Luce (norm/raw + 95% CI + quad p05/p95), Tenhou pt7d,
pt9d_rel, Mean Rank, Houou/Tokujou Stable Dan, rank rates, mean score, AIVAT VR,
and AIVAT max|z|, plus Red/Yellow Alert graphs on strictly separated chart titles.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

if "CLEARML_CONFIG_FILE" not in os.environ:
    _default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
    if _default_conf.exists():
        os.environ["CLEARML_CONFIG_FILE"] = str(_default_conf)


def _log_scalar(logger: Any | None, title: str, series: str, val: Any, it: int) -> None:
    if logger is None or val is None or isinstance(val, bool):
        return
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return
    if math.isfinite(fv):
        logger.report_scalar(title=title, series=series, value=fv, iteration=it)


def _scale120(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return (120.0 * fv) if math.isfinite(fv) else None


def log_eval_record(
    logger: Any | None, rec: dict[str, Any], opp_tag: str, it: int
) -> tuple[int, int]:
    """Emit all unit-isolated eval charts + alert graphs; returns (red_count, yellow_count)."""
    pfx = f"Eval_{opp_tag}"
    _log_scalar(logger, f"{pfx}/Arena_PL_Norm", "mean", rec.get("arena_pl_norm"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "mean", rec.get("arena_pl_raw"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "ci95_lo", rec.get("arena_pl_raw_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "ci95_hi", rec.get("arena_pl_raw_ci95_hi"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "raw_pre_aivat", rec.get("raw_arena_pl_raw"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw_Tails", "quad_p05", rec.get("arena_pl_raw_p05"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw_Tails", "quad_p95", rec.get("arena_pl_raw_p95"), it)

    # RiichiDev PL on Tenhou-matched integer payout scale: 120 * arena_pl_raw = {+90, +50, -10, -130}
    _log_scalar(logger, f"{pfx}/Arena_PL120", "pl120", _scale120(rec.get("arena_pl_raw")), it)
    _log_scalar(
        logger, f"{pfx}/Arena_PL120", "ci95_lo", _scale120(rec.get("arena_pl_raw_ci95_lo")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120", "ci95_hi", _scale120(rec.get("arena_pl_raw_ci95_hi")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120", "raw_pre_aivat", _scale120(rec.get("raw_arena_pl_raw")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120_Tails", "quad_p05", _scale120(rec.get("arena_pl_raw_p05")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120_Tails", "quad_p95", _scale120(rec.get("arena_pl_raw_p95")), it
    )

    d1 = rec.get("dir_1v3") or {}
    d3 = rec.get("dir_3v1_opp") or {}
    _log_scalar(logger, f"{pfx}/Arena_PL_Bidir", "1v3_pl_raw", d1.get("arena_pl_raw"), it)
    _log_scalar(
        logger, f"{pfx}/Arena_PL120_Bidir", "1v3_pl120", _scale120(d1.get("arena_pl_raw")), it
    )
    if isinstance(d3.get("arena_pl_raw"), (int, float)):
        _log_scalar(
            logger, f"{pfx}/Arena_PL_Bidir", "3v1_neg_opp_pl_raw", -float(d3["arena_pl_raw"]), it
        )
        _log_scalar(
            logger,
            f"{pfx}/Arena_PL120_Bidir",
            "3v1_neg_opp_pl120",
            -120.0 * float(d3["arena_pl_raw"]),
            it,
        )

    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "pt7d", rec.get("pt_7d"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "ci95_lo", rec.get("pt_7d_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "ci95_hi", rec.get("pt_7d_ci95_hi"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "raw_pre_aivat", rec.get("raw_pt_7d"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d_Tails", "quad_p05", rec.get("pt_7d_p05"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d_Tails", "quad_p95", rec.get("pt_7d_p95"), it)

    _log_scalar(logger, f"{pfx}/Tenhou_PT_9d_Rel", "pt9d_rel", rec.get("pt_9d_rel"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_9d_Rel", "ci95_lo", rec.get("pt_9d_rel_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_9d_Rel", "ci95_hi", rec.get("pt_9d_rel_ci95_hi"), it)

    _log_scalar(logger, f"{pfx}/Mean_Rank", "mean_rank", rec.get("mean_rank"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank", "ci95_lo", rec.get("mean_rank_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank", "ci95_hi", rec.get("mean_rank_ci95_hi"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank_Tails", "quad_p05", rec.get("mean_rank_p05"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank_Tails", "quad_p95", rec.get("mean_rank_p95"), it)

    _log_scalar(logger, f"{pfx}/Stable_Dan", "houou_dan", rec.get("stable_dan_houou"), it)
    _log_scalar(logger, f"{pfx}/Stable_Dan", "tokujou_dan", rec.get("stable_dan_tokujou"), it)

    rr = rec.get("rank_rates")
    if isinstance(rr, list) and len(rr) == 4:
        for i, label in enumerate(("r1", "r2", "r3", "r4")):
            _log_scalar(logger, f"{pfx}/Rank_Rates", label, rr[i], it)

    _log_scalar(logger, f"{pfx}/Mean_Score", "mean_score", rec.get("mean_score"), it)
    _log_scalar(logger, f"{pfx}/AIVAT_VR", "vr_factor", rec.get("aivat_vr_factor"), it)
    _log_scalar(logger, f"{pfx}/AIVAT_MaxAbsZ", "max_abs_z", rec.get("aivat_max_abs_z"), it)
    _log_scalar(logger, f"{pfx}/Eval_Speed", "games_per_sec", rec.get("games_per_sec"), it)

    # Bidirectional symmetry diagnostic
    p1 = d1.get("arena_pl_raw")
    s1 = d1.get("arena_pl_raw_se")
    p3 = d3.get("arena_pl_raw")
    s3 = d3.get("arena_pl_raw_se")
    z_asym = 0.0
    asym_raw = 0.0
    if isinstance(p1, (int, float)) and isinstance(p3, (int, float)):
        asym_raw = abs(float(p1) + float(p3))
        _log_scalar(logger, f"{pfx}/Bidir_Asymmetry_PL120", "abs_diff_pl120", 120.0 * asym_raw, it)
        if isinstance(s1, (int, float)) and isinstance(s3, (int, float)):
            comb = math.hypot(float(s1), float(s3))
            if comb > 1.0e-9:
                z_asym = asym_raw / comb
                _log_scalar(logger, f"{pfx}/Bidir_Asymmetry_Z", "asymmetry_z", z_asym, it)

    # Stage 5 Rung-1..4 search diagnostics
    srung = float(rec.get("search_rung", 0) or 0)
    if srung > 0.0:
        _log_scalar(logger, f"{pfx}/Search_Latency_ms", "mean_ms", rec.get("search_ms_mean"), it)
        _log_scalar(logger, f"{pfx}/Search_Latency_ms", "p95_ms", rec.get("search_ms_p95"), it)
        _log_scalar(logger, f"{pfx}/Search_Latency_ms", "max_ms", rec.get("search_ms_max"), it)
        _log_scalar(
            logger, f"{pfx}/Search_Rates", "override_rate", rec.get("search_override_rate"), it
        )
        _log_scalar(
            logger, f"{pfx}/Search_Rates", "voi_skip_rate", rec.get("search_voi_skip_rate"), it
        )
        _log_scalar(logger, f"{pfx}/Search_Rates", "oorasu_rate", rec.get("search_oorasu_rate"), it)
        _log_scalar(
            logger,
            f"{pfx}/Search_Rates",
            "stratified_rate",
            rec.get("search_stratified_rate"),
            it,
        )
        cpol = rec.get("search_cont_policy_fracs")
        if isinstance(cpol, list) and len(cpol) == 3:
            _log_scalar(logger, f"{pfx}/Search_Cont_Policy", "neutral", cpol[0], it)
            _log_scalar(logger, f"{pfx}/Search_Cont_Policy", "safety", cpol[1], it)
            _log_scalar(logger, f"{pfx}/Search_Cont_Policy", "value", cpol[2], it)
        _log_scalar(
            logger, f"{pfx}/Search_Confirm", "eb_lower_mean", rec.get("search_confirm_eb_mean"), it
        )
        _log_scalar(
            logger, f"{pfx}/Search_Confirm", "sparta_z_mean", rec.get("search_sparta_z_mean"), it
        )

    # Eval Red / Yellow Alerts (40-test Bonferroni + conservation + symmetry + Stage-5 search)
    mz = float(rec.get("aivat_max_abs_z", 0.0) or 0.0)
    aivat_applied = bool(rec.get("aivat_applied", True))
    gdone = float(rec.get("games_completed", 0.0) or 0.0)
    mscore = float(rec.get("mean_score", 25000.0) or 25000.0)
    vr = float(rec.get("aivat_vr_factor", 1.5) or 1.5)
    rr_bad = isinstance(rr, list) and len(rr) == 4 and abs(sum(float(x) for x in rr) - 1.0) > 0.01

    red_bias = 1 if (aivat_applied and mz > 4.50) else 0
    yel_bias = 1 if (aivat_applied and 3.85 < mz <= 4.50) else 0
    red_cons = 1 if (gdone <= 0.0 or rr_bad or mscore < 10000.0 or mscore > 40000.0) else 0
    red_asym = (
        1 if (bool(rec.get("bidirectional", False)) and z_asym > 5.0 and asym_raw > 0.06) else 0
    )
    yel_asym = (
        1
        if (
            bool(rec.get("bidirectional", False))
            and not red_asym
            and z_asym > 3.5
            and asym_raw > 0.04
        )
        else 0
    )
    yel_vr = 1 if (aivat_applied and gdone >= 512.0 and vr < 1.02) else 0
    sp95 = float(rec.get("search_ms_p95", 0.0) or 0.0)
    scalls = float(rec.get("search_calls", 0.0) or 0.0)
    sovr = rec.get("search_override_rate")
    red_slat = 1 if (srung > 0.0 and sp95 > 2800.0) else 0
    yel_slat = 1 if (srung > 0.0 and not red_slat and sp95 > 500.0) else 0
    yel_sovr = (
        1
        if (
            srung > 0.0
            and scalls >= 100.0
            and isinstance(sovr, (int, float))
            and (float(sovr) < 0.015 or float(sovr) > 0.70)
        )
        else 0
    )
    red_cnt = red_bias + red_cons + red_asym + red_slat
    yel_cnt = yel_bias + yel_asym + yel_vr + yel_slat + yel_sovr
    sev = 2 if red_cnt > 0 else (1 if yel_cnt > 0 else 0)
    _log_scalar(logger, "Alerts/Summary_Counts", "red_count", red_cnt, it)
    _log_scalar(logger, "Alerts/Summary_Counts", "yellow_count", yel_cnt, it)
    _log_scalar(logger, "Alerts/Severity_Level", "severity_0ok_1yel_2red", sev, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"aivat_bias_{opp_tag}", red_bias, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"conservation_{opp_tag}", red_cons, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"bidir_asym_{opp_tag}", red_asym, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"search_lat_red_{opp_tag}", red_slat, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"aivat_z_watch_{opp_tag}", yel_bias, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"bidir_asym_{opp_tag}", yel_asym, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"aivat_vr_deg_{opp_tag}", yel_vr, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"search_lat_warn_{opp_tag}", yel_slat, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"search_ovr_anom_{opp_tag}", yel_sovr, it)
    return red_cnt, yel_cnt


def _git_and_gpu_env() -> dict[str, str]:
    env = {
        "git_sha": "unknown",
        "git_branch": "unknown",
        "git_subject": "unknown",
        "git_dirty": "unknown",
        "gpu_info": "unknown",
        "hostname": os.uname().nodename,
        "cwd": os.getcwd(),
    }
    try:
        env["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], text=True, timeout=3.0
        ).strip()
        env["git_branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, timeout=3.0
        ).strip()
        env["git_subject"] = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%s"], text=True, timeout=3.0
        ).strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], text=True, timeout=3.0)
        env["git_dirty"] = "dirty" if st.strip() else "clean"
    except (subprocess.SubprocessError, OSError):
        pass
    try:
        env["gpu_info"] = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=3.0,
            )
            .strip()
            .splitlines()[0]
        )
    except (subprocess.SubprocessError, OSError, IndexError):
        pass
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload eval-v72 JSONs to ClearML with alerts")
    ap.add_argument("--project", default="Hydra3/v7.2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--iter", type=int, default=0, help="Checkpoint generation/iteration index")
    ap.add_argument("--tags", default="v7.2,eval,plackett_luce,aivat")
    ap.add_argument(
        "--description",
        default="",
        help="Verbose Markdown description of eval objective, checkpoints, setup, and findings",
    )
    ap.add_argument("--config-json", default="", help="Optional extra JSON config dictionary")
    ap.add_argument(
        "--log-file",
        action="append",
        default=[],
        help="Optional raw eval log file(s) to stream verbatim into ClearML Console and attach",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("json_files", nargs="+", help="One or more eval-v72 JSON files")
    args = ap.parse_args()

    loaded: list[tuple[Path, dict[str, Any]]] = []
    for jf in args.json_files:
        p = Path(jf)
        loaded.append((p, json.loads(p.read_text(encoding="utf-8"))))

    env_meta = _git_and_gpu_env()
    extra_cfg: dict[str, Any] = {}
    if args.config_json:
        try:
            parsed = json.loads(args.config_json)
            if isinstance(parsed, dict):
                extra_cfg = parsed
        except json.JSONDecodeError:
            pass

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    summary_lines = [
        f"# {args.name}",
        "",
        "## Objective & Methodology",
        args.description.strip()
        if args.description.strip()
        else (
            "Hydra3 v7.2 GPU-native MahCu paired bidirectional Plackett-Luce AIVAT evaluation. "
            "Reports RiichiDev Arena PL120 ({+90, +50, -10, -130}), raw PL, Tenhou pt7d, pt9d_rel, "
            "Mean Rank, Stable Dan, AIVAT variance reduction & bias z-audit, and search telemetry."
        ),
        "",
        "## Provenance & Hardware Environment",
        f"- **Git Commit:** `{env_meta['git_sha']}` (`{env_meta['git_branch']}`, `{env_meta['git_dirty']}`)",
        f"- **Commit Subject:** {env_meta['git_subject']}",
        f"- **GPU / Driver:** `{env_meta['gpu_info']}`",
        f"- **Host / CWD:** `{env_meta['hostname']}` | `{env_meta['cwd']}`",
        f"- **Iteration:** `{args.iter}` | **Tags:** `{', '.join(tags)}`",
        "",
        "## Evaluated Benchmarks",
    ]
    eval_cfg_dict: dict[str, Any] = dict(extra_cfg)
    for idx, (p, rec) in enumerate(loaded):
        opp_tag = str(rec.get("opp_type", p.stem))
        pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
        pl_se = float(rec.get("arena_pl_raw_se", 0.0) or 0.0)
        summary_lines.append(
            f"- **`{p.name}`** (`{opp_tag}`, `N={rec.get('games_completed')}`, "
            f"`bidir={rec.get('bidirectional')}`, `aivat={rec.get('aivat_applied')}`, "
            f"`search_rung={rec.get('search_rung', 0)}`):\n"
            f"  - Candidate: `{rec.get('cand_ckpt', 'unknown')}` (`{rec.get('cand_arch', '?')}`)\n"
            f"  - Opponent: `{rec.get('opp_ckpt', 'unknown')}` (`{opp_tag}`)\n"
            f"  - **PL120:** `{120.0 * pl_raw:+.2f} ± {120.0 * pl_se:.2f}` "
            f"(raw `{pl_raw:+.4f} ± {pl_se:.4f}`), **pt7d:** `{rec.get('pt_7d', 0.0):+.2f} ± {rec.get('pt_7d_se', 0.0):.2f}`, "
            f"**pt9d_rel:** `{rec.get('pt_9d_rel', 0.0):+.2f}`, **MR:** `{rec.get('mean_rank', 2.5):.4f}`, "
            f"**VR:** `{rec.get('aivat_vr_factor', 1.0):.2f}x` (`max|z|={rec.get('aivat_max_abs_z', 0.0):.2f}`)"
        )
        if float(rec.get("search_rung", 0) or 0) > 0.0:
            summary_lines.append(
                f"  - **Search Rung-{rec.get('search_rung')}:** "
                f"`worlds={rec.get('search_worlds')}`, `screen={rec.get('search_screen_worlds')}`, "
                f"`confirm={rec.get('search_confirm_worlds')}`, `tau={rec.get('search_tau')}`, "
                f"`override={100.0 * float(rec.get('search_override_rate', 0.0) or 0.0):.2f}%`, "
                f"`ms(mean/p95/max)={rec.get('search_ms_mean', 0.0):.2f}/"
                f"{rec.get('search_ms_p95', 0.0):.2f}/{rec.get('search_ms_max', 0.0):.2f}`"
            )
        eval_cfg_dict[f"eval_{idx}_{p.stem}"] = {
            k: rec.get(k)
            for k in (
                "cand_ckpt",
                "cand_arch",
                "opp_ckpt",
                "opp_type",
                "games_completed",
                "seed",
                "bidirectional",
                "aivat_applied",
                "search_rung",
                "search_worlds",
                "search_screen_worlds",
                "search_confirm_worlds",
                "search_tau",
            )
            if k in rec
        }
    verbose_desc = "\n".join(summary_lines)

    task = None
    logger = None
    if not args.dry_run:
        from clearml import Task

        task = Task.init(
            project_name=args.project,
            task_name=args.name,
            task_type=Task.TaskTypes.testing,
            tags=tags,
            auto_connect_frameworks=False,
            auto_resource_monitoring=False,
        )
        task.set_comment(verbose_desc)
        task.connect(eval_cfg_dict, name="EvalConfig")
        task.connect(env_meta, name="Environment")
        try:
            task.set_user_properties(
                {"name": "git_sha", "value": env_meta["git_sha"], "description": "HEAD commit SHA"},
                {
                    "name": "gpu",
                    "value": env_meta["gpu_info"],
                    "description": "GPU hardware & driver",
                },
                {
                    "name": "num_json_files",
                    "value": str(len(loaded)),
                    "description": "Number of eval JSONs logged",
                },
                {
                    "name": "iter",
                    "value": str(args.iter),
                    "description": "Checkpoint generation/iteration",
                },
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            print(
                f"[v72_clearml_eval_log] WARN: set_user_properties failed: {exc}", file=sys.stderr
            )
        logger = task.get_logger()
        logger.report_text(verbose_desc, print_console=False)
        print(f"[v72_clearml_eval_log] task_id={task.id} url={task.get_output_log_web_page()}")

    tot_r = 0
    tot_y = 0
    for _idx, (p, rec) in enumerate(loaded):
        opp_tag = (
            p.stem
            if len(loaded) > 1
            and len({str(r.get("opp_type", fp.stem)) for fp, r in loaded}) < len(loaded)
            else str(rec.get("opp_type", p.stem))
        )
        rc, yc = log_eval_record(logger, rec, opp_tag, args.iter)
        tot_r += rc
        tot_y += yc
        pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
        line = (
            f"[eval-log] {p.name} ({opp_tag}): PL120={120.0 * pl_raw:+.2f} "
            f"(PL_raw={pl_raw:+.4f}) pt7d={rec.get('pt_7d', 0.0):+.2f} "
            f"pt9d_rel={rec.get('pt_9d_rel', 0.0):+.2f} "
            f"MR={rec.get('mean_rank', 2.5):.4f} red={rc} yellow={yc}"
        )
        print(line)
        if logger is not None:
            logger.report_text(line, print_console=False)
        if task is not None:
            try:
                task.upload_artifact(name=f"eval_{p.stem}", artifact_object=str(p))
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                print(
                    f"[v72_clearml_eval_log] WARN: upload_artifact eval_{p.stem} failed: {exc}",
                    file=sys.stderr,
                )

    for lf in args.log_file:
        lp = Path(lf)
        if lp.exists():
            txt = lp.read_text(encoding="utf-8", errors="replace")
            if logger is not None and txt.strip():
                logger.report_text(f"=== Raw Log: {lp.name} ===\n{txt}", print_console=False)
            if task is not None:
                try:
                    task.upload_artifact(name=f"log_{lp.stem}", artifact_object=str(lp))
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    print(
                        f"[v72_clearml_eval_log] WARN: upload_artifact log_{lp.stem} failed: {exc}",
                        file=sys.stderr,
                    )

    if logger is not None:
        logger.flush()
    if task is not None:
        task.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
