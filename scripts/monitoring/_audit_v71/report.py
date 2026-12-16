"""Top-level v7.1 audit orchestrator, human-readable formatter, and CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .gates_rl import evaluate_gate_c
from .io_metrics import (
    EXACT_PRECISION_MODES,
    AuditContext,
    _as_int,
    _check_provenance,
    _dynamic_league_rk_null,
    _gen_of,
    _load_json_or_last_jsonl,
    _run_cmd,
    _step_of,
    fmt,
    parse_log,
)
from .rules_bc import evaluate_gate_a, evaluate_gate_b
from .rules_phase5 import check_phase5_and_rl
from .rules_ppo_eval import check_eval_and_critic
from .rules_ppo_opt import check_opt_and_diag


def evaluate_log(
    log_path: str | Path,
    *,
    max_gen: int | None = None,
    check_liveness: bool = False,
    check_services: bool | None = None,
    repo_dir: str | Path | None = None,
    manifest: dict[str, Any] | None = None,
    stage1_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all non-lying RED/YELLOW audit rules on a Hydra3 BC or PPO JSONL log."""
    if check_services is not None:
        check_liveness = bool(check_services)
    p = Path(log_path)
    d = parse_log(p, max_gen=max_gen)
    all_gens = d["gens"]
    ppo = [r for r in all_gens if not r.get("critic_only")]
    lat = ppo[-1] if ppo else (all_gens[-1] if all_gens else None)
    lok = lat if (lat and not lat.get("critic_only")) else {}
    is_ppo = bool(all_gens or d["start"])
    w10 = ppo[-10:]
    ago25 = (
        ppo[max(0, len(ppo) - 35) : max(0, len(ppo) - 25)]
        if len(ppo) > 25
        else ppo[: max(0, len(ppo) - 10)]
    )

    start = d["start"] or d["bc_start"] or {}
    precision = str(start.get("precision") or "").lower()
    is_exact_prec = precision in EXACT_PRECISION_MODES
    is_bf16_prec = "bf16" in precision or precision == "fp8"
    lat_gen = _as_int(lok.get("generation")) if lok else None
    pa_kl_gens = _as_int(start.get("phase_a_gens")) or 150
    pb_kl_gens = _as_int(start.get("phase_b_gens")) or 200
    in_phase_a = (lat_gen is None) or (lat_gen < pa_kl_gens)
    in_phase_b = (not in_phase_a) and (lat_gen < pa_kl_gens + pb_kl_gens)
    in_phase_c = (not in_phase_a) and (not in_phase_b)
    nonzero_evals = [e for e in d["evals"] if (_gen_of(e) or 0) > 0]

    red: list[str] = []
    yellow: list[str] = []
    metrics: dict[str, Any] = {
        "log_path": str(p),
        "mode": (
            "ppo"
            if (all_gens or d["start"])
            else (
                "bc"
                if (d["bc_chunks"] or d["bc_vals"] or d["bc_start"])
                else ("eval" if (d["eval_v71s"] or d["gauntlets"]) else "empty")
            )
        ),
        "precision": precision or "unknown",
        "latest_gen": _gen_of(lat) if lat else None,
        "latest_bc_step": _step_of(d["bc_vals"][-1])
        if d["bc_vals"]
        else (_step_of(d["bc_chunks"][-1]) if d["bc_chunks"] else None),
        "total_gens": len(all_gens),
        "ppo_gens": len(ppo),
        "phases": len(d["phases"]) or len(d["bc_phases"]),
    }

    # Optional live systemd & log staleness checks (off by default for archived/inline audits).
    if check_liveness:
        now = time.time()
        svcs = _run_cmd(
            [
                "systemctl",
                "--user",
                "is-active",
                "hydra3-stage2-ppo.service",
                "hydra3-stage2-clearml.service",
            ]
        ).splitlines()
        ppo_svc, cml_svc = (svcs + ["unknown", "unknown"])[:2]
        st = p.stat() if p.exists() else None
        log_age = (now - st.st_mtime) if st else float("inf")
        metrics["liveness"] = {"ppo_svc": ppo_svc, "clearml_svc": cml_svc, "log_age_s": log_age}
        if ppo_svc != "active":
            red.append(f"ppo_svc={ppo_svc}")
        if cml_svc != "active":
            red.append(f"clearml_svc={cml_svc}")
        if log_age > 180.0:
            red.append(f"log_stale={log_age:.0f}s>180s")

    # Provenance consistency check (binary vs live repo / launch manifest).
    prov_red, prov_yellow = _check_provenance(start, repo_dir, manifest)
    red.extend(prov_red)
    yellow.extend(prov_yellow)

    ctx = AuditContext(
        d=d,
        all_gens=all_gens,
        ppo=ppo,
        lat=lat,
        lok=lok,
        w10=w10,
        ago25=ago25,
        start=start,
        precision=precision,
        is_ppo=is_ppo,
        is_exact_prec=is_exact_prec,
        is_bf16_prec=is_bf16_prec,
        stage1_baselines=stage1_baselines,
        lat_gen=lat_gen,
        in_phase_a=in_phase_a,
        in_phase_b=in_phase_b,
        in_phase_c=in_phase_c,
        nonzero_evals=nonzero_evals,
        red=red,
        yellow=yellow,
        metrics=metrics,
    )
    check_opt_and_diag(ctx)
    check_eval_and_critic(ctx)
    check_phase5_and_rl(ctx)

    # League summary with dynamic null
    rk_null, rk_null_src = _dynamic_league_rk_null(d, ppo)
    metrics["league_rk_null"] = rk_null
    metrics["league_rk_null_source"] = rk_null_src

    verdict = "RED" if red else ("YELLOW" if yellow else "HEALTHY")
    return {
        "verdict": verdict,
        "red_count": len(red),
        "yellow_count": len(yellow),
        "red": red,
        "yellow": yellow,
        "metrics": metrics,
        "parsed_summary": {
            "gens": len(all_gens),
            "evals_anchor": len(d["evals"]),
            "evals_audit": len(d["evals_audit"]),
            "evals_prev_best": len(d["evals_prev_best"]),
            "eval_v71s": len(d["eval_v71s"]),
            "mortal_evals": len(d["mortal_evals"]),
            "vals": len(d["vals"]),
            "wdiags": len(d["wdiags"]),
            "bc_chunks": len(d["bc_chunks"]),
            "bc_vals": len(d["bc_vals"]),
        },
    }


def format_audit_report(result: dict[str, Any], gate_result: dict[str, Any] | None = None) -> str:
    """Format a compact, scannable human-readable audit report."""
    m = result["metrics"]
    lines = [
        f"=== HYDRA3 v7.1 NON-LYING AUDIT ({m.get('mode')}, precision={m.get('precision')}) ===",
        f"log: {m.get('log_path')} | gens={m.get('total_gens')} (ppo={m.get('ppo_gens')}) latest_gen={m.get('latest_gen')} phases={m.get('phases')}",
        f"policy/kl: w10_pi={fmt(m.get('w10_policy_loss'), '+.6f')} (pos_frac={fmt(m.get('w10_policy_loss_pos_frac'), '.2f')}) | w10_kl={fmt(m.get('w10_anchor_kl_rev'), '.5f')} d25g={fmt(m.get('kl_delta_25g'), '+.5f')} pt25g={fmt(m.get('kl_point_delta_25g'), '+.5f')} | ep0_kl={fmt(m.get('ep0_pre_opt_kl'), '.2e')}",
    ]
    wd = m.get("weight_diag_latest")
    if isinstance(wd, dict):
        lines.append(
            f"weights[g{wd.get('gen')}]: enc_cos={fmt(wd.get('enc_win_cos'), '+.4f')} r2_4={fmt(wd.get('enc_win_r2_4'), '.3f')} r2_cum={fmt(wd.get('enc_r2_derived'), '.3f')} l2_snr={fmt(wd.get('enc_l2_snr'), '.3f')} | snet_cos={fmt(wd.get('score_net_win_cos'), '+.4f')} score3={fmt(wd.get('score3_w_norm'), '.4f')} (ref={fmt(m.get('score3_ref_dynamic'), '.4f')})"
        )
    ae = m.get("anchor_eval_latest")
    if isinstance(ae, dict):
        lines.append(
            f"eval[g{ae.get('gen')}]: dRk={fmt(ae.get('rank_delta'), '+.4f')} D*={fmt(ae.get('d_star_phoenix'), '.2f')} dWin={fmt(ae.get('dWin'), '+.4f')} dHoujuu={fmt(ae.get('dHoujuu'), '+.4f')} dW-dH={fmt(ae.get('dWin_minus_dHoujuu'), '+.4f')} dCall={fmt(ae.get('dCall'), '+.4f')}"
        )
    me = m.get("mortal_eval_latest")
    if isinstance(me, dict):
        lines.append(
            f"mortal[g{me.get('gen')}]: rk={fmt(me.get('mean_rank'), '.4f')} (best=g{me.get('best_gen')} {fmt(me.get('best_mean_rank'), '.4f')}) D*={fmt(me.get('stable_rank_phoenix'), '.2f')} p4={fmt(me.get('p4'), '.4f')} fuuro={fmt(me.get('fuuro_rate'), '.4f')} hj={fmt(me.get('houjuu_rate'), '.4f')}"
        )
    lines.append(
        f"  RED ({result['red_count']}): " + (", ".join(result["red"]) if result["red"] else "none")
    )
    lines.append(
        f"  YELLOW ({result['yellow_count']}): "
        + (", ".join(result["yellow"]) if result["yellow"] else "none")
    )
    lines.append(f"VERDICT: {result['verdict']}")
    if gate_result is not None:
        s = gate_result["summary"]
        lines.append(
            f"\n=== GATE {gate_result['gate']} EVALUATION: {gate_result['status']} "
            f"(pass={s['pass']} warn={s['warn']} fail={s['fail']} missing={s['missing']}) ==="
        )
        for chk in gate_result["checks"]:
            lines.append(
                f"  [{chk['status']:7s}] {chk['category']} / {chk['metric']}: {chk['value_str']} (target: {chk['target']})"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hydra3 v7.1 non-lying RED/YELLOW audit & Gate A/B/C evaluator"
    )
    parser.add_argument("--log", default="", help="Path to BC or PPO JSONL train.log")
    parser.add_argument(
        "--json-out", default="", help="Optional path to write structured JSON report"
    )
    parser.add_argument(
        "--gate",
        default="none",
        choices=["none", "A", "B", "C"],
        help="Run Go/No-Go Gate A, B, or C",
    )
    parser.add_argument("--val-json", default="", help="Gate B validation JSON/JSONL report")
    parser.add_argument("--gauntlet-json", default="", help="Gate B Mortal-v4 gauntlet JSON report")
    parser.add_argument(
        "--legacy-json", default="", help="Optional Gate B legacy anchor gauntlet JSON report"
    )
    parser.add_argument(
        "--max-gen",
        type=int,
        default=None,
        help="Optional upper generation cutoff for retroactive audit",
    )
    parser.add_argument(
        "--repo-dir", default="", help="Optional git repo path for provenance HEAD verification"
    )
    parser.add_argument(
        "--manifest", default="", help="Optional phase manifest JSON for provenance verification"
    )
    parser.add_argument(
        "--check-system",
        action="store_true",
        help="Also check live systemd services and log staleness",
    )
    parser.add_argument(
        "--stage1-val-ce",
        type=float,
        default=None,
        help="Optional Stage-1 baseline val_ce override",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress human-readable stdout report"
    )
    args = parser.parse_args(argv)

    manifest_data = _load_json_or_last_jsonl(args.manifest) if args.manifest else None
    stage1_baselines = {"val_ce": args.stage1_val_ce} if args.stage1_val_ce is not None else None

    audit_res: dict[str, Any] | None = None
    if args.log:
        audit_res = evaluate_log(
            args.log,
            max_gen=args.max_gen,
            check_liveness=args.check_system,
            repo_dir=args.repo_dir or None,
            manifest=manifest_data,
            stage1_baselines=stage1_baselines,
        )

    gate_res: dict[str, Any] | None = None
    if args.gate == "A":
        if not args.log:
            parser.error("--gate A requires --log")
        gate_res = evaluate_gate_a(args.log)
    elif args.gate == "B":
        if not args.val_json and not args.gauntlet_json:
            parser.error("--gate B requires --val-json and/or --gauntlet-json")
        gate_res = evaluate_gate_b(
            args.val_json or None, args.gauntlet_json or None, args.legacy_json or None
        )
    elif args.gate == "C":
        if not args.log:
            parser.error("--gate C requires --log")
        gate_res = evaluate_gate_c(args.log, stage1_baselines=stage1_baselines)

    if audit_res is None and gate_res is None:
        parser.error("Provide --log and/or --gate B with --val-json/--gauntlet-json")

    payload: dict[str, Any] = {}
    if audit_res is not None:
        payload["audit"] = audit_res
    if gate_res is not None:
        payload["gate"] = gate_res

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        if audit_res is not None:
            print(format_audit_report(audit_res, gate_res))
        elif gate_res is not None:
            s = gate_res["summary"]
            print(
                f"=== GATE {gate_res['gate']} EVALUATION: {gate_res['status']} "
                f"(pass={s['pass']} warn={s['warn']} fail={s['fail']} missing={s['missing']}) ==="
            )
            for chk in gate_res["checks"]:
                print(
                    f"  [{chk['status']:7s}] {chk['category']} / {chk['metric']}: {chk['value_str']} (target: {chk['target']})"
                )

    return 0
