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

    # Eval Red / Yellow Alerts (40-test Bonferroni for 20 channels x 2 bidir directions)
    mz = float(rec.get("aivat_max_abs_z", 0.0) or 0.0)
    aivat_applied = bool(rec.get("aivat_applied", True))
    red_bias = 1 if (aivat_applied and mz > 4.50) else 0
    yel_bias = 1 if (aivat_applied and 3.85 < mz <= 4.50) else 0
    red_cnt = red_bias
    yel_cnt = yel_bias
    sev = 2 if red_cnt > 0 else (1 if yel_cnt > 0 else 0)
    _log_scalar(logger, "Alerts/Summary_Counts", "red_count", red_cnt, it)
    _log_scalar(logger, "Alerts/Summary_Counts", "yellow_count", yel_cnt, it)
    _log_scalar(logger, "Alerts/Severity_Level", "severity_0ok_1yel_2red", sev, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"aivat_bias_{opp_tag}", red_bias, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"aivat_z_watch_{opp_tag}", yel_bias, it)
    return red_cnt, yel_cnt


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload eval-v72 JSONs to ClearML with alerts")
    ap.add_argument("--project", default="Hydra3/v7.2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--iter", type=int, default=0, help="Checkpoint generation/iteration index")
    ap.add_argument("--tags", default="v7.2,eval,plackett_luce,aivat")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("json_files", nargs="+", help="One or more eval-v72 JSON files")
    args = ap.parse_args()

    task = None
    logger = None
    if not args.dry_run:
        from clearml import Task

        task = Task.init(
            project_name=args.project,
            task_name=args.name,
            task_type=Task.TaskTypes.testing,
            tags=[t.strip() for t in args.tags.split(",") if t.strip()],
            auto_connect_frameworks=False,
            auto_resource_monitoring=False,
        )
        logger = task.get_logger()
        print(f"[v72_clearml_eval_log] task_id={task.id} url={task.get_output_log_web_page()}")

    tot_r = 0
    tot_y = 0
    for jf in args.json_files:
        p = Path(jf)
        rec = json.loads(p.read_text(encoding="utf-8"))
        opp_tag = str(rec.get("opp_type", p.stem))
        rc, yc = log_eval_record(logger, rec, opp_tag, args.iter)
        tot_r += rc
        tot_y += yc
        pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
        print(
            f"[eval-log] {p.name} ({opp_tag}): PL120={120.0 * pl_raw:+.2f} "
            f"(PL_raw={pl_raw:+.4f}) pt7d={rec.get('pt_7d', 0.0):+.2f} "
            f"pt9d_rel={rec.get('pt_9d_rel', 0.0):+.2f} "
            f"MR={rec.get('mean_rank', 2.5):.4f} red={rc} yellow={yc}"
        )

    if logger is not None:
        logger.flush()
    if task is not None:
        task.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
