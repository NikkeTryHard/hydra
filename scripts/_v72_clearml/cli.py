"""CLI entrypoint for uploading Hydra3 v7.2 eval-v72 JSONs to ClearML."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .clearml_io import _log_scalar, log_composite_and_dual_ruler, log_eval_record
from .collect import compute_dual_ruler_verdict, compute_paired_composite_se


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
        "--hardware-label",
        default="",
        help="Optional hardware/GPU label override (for remote GH200 / TPU evals logged locally)",
    )
    ap.add_argument(
        "--git-sha",
        default="",
        help="Optional git commit SHA override (for remote evals logged locally)",
    )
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
    if args.hardware_label.strip():
        env_meta["gpu_info"] = args.hardware_label.strip()
    if args.git_sha.strip():
        env_meta["git_sha"] = args.git_sha.strip()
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
    canonical_opp_recs: dict[str, dict[str, Any]] = {}
    for idx, (p, rec) in enumerate(loaded):
        opp_tag = str(rec.get("opp_type", p.stem))
        ot_l = opp_tag.lower()
        stem_l = p.stem.lower()
        if "_latest" not in stem_l and not stem_l.startswith("latest_"):
            if "mortal" in ot_l or "mortal" in stem_l:
                canonical_opp_recs.setdefault("mortal0308", rec)
            elif "epsilon" in ot_l or "epsilon" in stem_l or "prism" in stem_l:
                canonical_opp_recs.setdefault("epsilon760", rec)
            elif ot_l == "v71" or "hydra711" in stem_l:
                canonical_opp_recs.setdefault("hydra711", rec)
        pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
        pl_se = float(rec.get("arena_pl_raw_se", 0.0) or 0.0)
        oof_r2 = rec.get("aivat_oof_r2")
        best_lam = rec.get("aivat_best_lambda")
        aivat_extra = ""
        if isinstance(oof_r2, (int, float)) and not isinstance(oof_r2, bool):
            lam_s = (
                f"{float(best_lam):.2f}"
                if isinstance(best_lam, (int, float))
                and not isinstance(best_lam, bool)
                and float(best_lam) >= 0.0
                else "null"
            )
            aivat_extra = f", `OOF_R2={float(oof_r2):.4f}`, `lambda={lam_s}`"
        summary_lines.append(
            f"- **`{p.name}`** (`{opp_tag}`, `N={rec.get('games_completed')}`, "
            f"`bidir={rec.get('bidirectional')}`, `aivat={rec.get('aivat_applied')}`, "
            f"`search_rung={rec.get('search_rung', 0)}`):\n"
            f"  - Candidate: `{rec.get('cand_ckpt', 'unknown')}` (`{rec.get('cand_arch', '?')}`)\n"
            f"  - Opponent: `{rec.get('opp_ckpt', 'unknown')}` (`{opp_tag}`, `prec={rec.get('opp_prec', 'auto')}`)\n"
            f"  - **PL120:** `{120.0 * pl_raw:+.2f} ± {120.0 * pl_se:.2f}` "
            f"(raw `{pl_raw:+.4f} ± {pl_se:.4f}`), **pt7d:** `{rec.get('pt_7d', 0.0):+.2f} ± {rec.get('pt_7d_se', 0.0):.2f}`, "
            f"**pt9d_rel:** `{rec.get('pt_9d_rel', 0.0):+.2f}`, **MR:** `{rec.get('mean_rank', 2.5):.4f}`, "
            f"**VR:** `{rec.get('aivat_vr_factor', 1.0):.2f}x` (`max|z|={rec.get('aivat_max_abs_z', 0.0):.2f}`{aivat_extra})"
        )
        if float(rec.get("combat_kyokus", 0) or 0) > 0.0:
            summary_lines.append(
                f"  - **Combat/Oorasu (`{int(rec.get('combat_kyokus', 0))}` kyokus):** "
                f"`win={100.0 * float(rec.get('win_rate', 0.0)):.2f}%`, "
                f"`dealin={100.0 * float(rec.get('dealin_rate', 0.0)):.2f}%`, "
                f"`riichi={100.0 * float(rec.get('riichi_rate', 0.0)):.2f}%`, "
                f"`call={100.0 * float(rec.get('call_rate', 0.0)):.2f}%`, "
                f"`dama={100.0 * float(rec.get('dama_rate', 0.0)):.2f}%`, "
                f"`avg_win={float(rec.get('avg_win_pts', 0.0)):.0f}`, "
                f"`avg_di={float(rec.get('avg_dealin_pts', 0.0)):.0f}`, "
                f"`cert_bot={100.0 * float(rec.get('cert_bottom_win_share', 0.0)):.2f}%`, "
                f"`s1_2->4={100.0 * float(rec.get('s1_2nd_to_4th_rate', 0.0)):.2f}%`, "
                f"`s4_4_esc={100.0 * float(rec.get('s4_4th_escape_rate', 0.0)):.2f}%`"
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
    ext3_preview = (
        compute_paired_composite_se(
            {
                k: canonical_opp_recs[k]
                for k in ("mortal0308", "epsilon760", "hydra711")
                if k in canonical_opp_recs
            }
        )
        if len(canonical_opp_recs) >= 2
        else None
    )
    dual_preview = compute_dual_ruler_verdict(canonical_opp_recs)
    if ext3_preview is not None or dual_preview is not None:
        summary_lines.extend(["", "## Paired-Wall Composite & Dual-Ruler Gate"])
    if ext3_preview is not None:
        summary_lines.append(
            f"- **External Composite ({'/'.join(ext3_preview['opponents'])}):** "
            f"`{ext3_preview['mean_pl120']:+.2f} ± {ext3_preview['se_paired']:.2f}` PL120 "
            f"(paired-wall SE=`{ext3_preview['se_paired']:.2f}` vs naive indep SE=`{ext3_preview['se_indep']:.2f}`, "
            f"inflation=`{100.0 * (ext3_preview['se_inflation_ratio'] - 1.0):+.1f}%`, "
            f"mean_corr=`{ext3_preview['mean_pair_corr']:+.3f}`, method=`{ext3_preview['se_method']}`)"
        )
        eval_cfg_dict["ext3_paired_summary"] = ext3_preview
    if dual_preview is not None:
        m = dual_preview["vs_mortal"]
        m_lbl = str(dual_preview["mortal_series_label"])
        e = dual_preview["vs_epsilon_prism"]
        summary_lines.append(
            f"- **Dual-Ruler Verdict:** `{dual_preview['verdict']}` "
            f"(dual_mean=`{dual_preview['dual_ruler_mean_pl120']:+.2f} ± {dual_preview['dual_ruler_se_paired']:.2f}` "
            f"paired / `{dual_preview['dual_ruler_se_indep']:.2f}` indep, "
            f"delta_vs_S1=`{dual_preview['dual_ruler_delta_vs_s1']:+.2f}`)\n"
            f"  - `{m_lbl}`: `{m['pl120']:+.2f} ± {m['se']:.2f}` PL120 "
            f"(delta_vs_S1=`{m['delta_vs_s1']:+.2f}`, prec=`{m['opp_prec']}`, fp32_verified=`{m['fp32_verified']}`)\n"
            f"  - `vs_epsilon_prism`: `{e['pl120']:+.2f} ± {e['se']:.2f}` PL120 "
            f"(delta_vs_S1=`{e['delta_vs_s1']:+.2f}`, prec=`{e['opp_prec']}`)"
        )
        eval_cfg_dict["dual_ruler_verdict"] = dual_preview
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

    # Emit unioned Summary_Counts across all logged evals at args.iter so earlier REDs are never overwritten
    if len(loaded) > 1:
        tot_sev = 2 if tot_r > 0 else (1 if tot_y > 0 else 0)
        _log_scalar(logger, "Alerts/Summary_Counts", "red_count", tot_r, args.iter)
        _log_scalar(logger, "Alerts/Summary_Counts", "yellow_count", tot_y, args.iter)
        _log_scalar(logger, "Alerts/Severity_Level", "severity_0ok_1yel_2red", tot_sev, args.iter)

    ext3_logged, dual_logged = log_composite_and_dual_ruler(logger, canonical_opp_recs, args.iter)
    if ext3_logged is not None:
        ext_line = (
            f"[eval-log] EXT-PAIRED ({'/'.join(ext3_logged['opponents'])}): "
            f"PL120={ext3_logged['mean_pl120']:+.2f} ± {ext3_logged['se_paired']:.2f} "
            f"(indep={ext3_logged['se_indep']:.2f}, corr={ext3_logged['mean_pair_corr']:+.3f}, "
            f"method={ext3_logged['se_method']})"
        )
        print(ext_line)
        if logger is not None:
            logger.report_text(ext_line, print_console=False)
    if dual_logged is not None:
        m = dual_logged["vs_mortal"]
        m_lbl = str(dual_logged["mortal_series_label"])
        e = dual_logged["vs_epsilon_prism"]
        dual_line = (
            f"[eval-log] DUAL-RULER={dual_logged['verdict']} "
            f"dual={dual_logged['dual_ruler_mean_pl120']:+.2f}±{dual_logged['dual_ruler_se_paired']:.2f} "
            f"({m_lbl}={m['pl120']:+.2f}±{m['se']:.2f} [fp32={m['fp32_verified']}], "
            f"vs_epsilon_prism={e['pl120']:+.2f}±{e['se']:.2f})"
        )
        print(dual_line)
        if logger is not None:
            logger.report_text(dual_line, print_console=False)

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
