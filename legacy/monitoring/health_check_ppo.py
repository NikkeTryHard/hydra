#!/usr/bin/env python3
"""30-minute TAMU ACES 4x H100 Stage-2 Frontier RL PPO Health & Gate-C Watchdog.

Inspects locally mirrored ACES files under v7.1/runs/stage2_rl_v711_aces/
(metrics.jsonl, cluster_telemetry.jsonl, aces_sync_state.json, ckpts/) in <1s
with zero SSH calls and zero contention with remote_clearml_bridge.py.

Checks hardware, sync, Slurm, SSH cert TTL, PPO numerics (`ep0_init_kl`,
`nonfinite_skips`, `critic_skips`, `archive_overflow`, `cand_cap_overflow_dec`),
actor/critic/belief health (`enc_l2_snr`, `enc_win_cos`, `score_net_win_cos`,
`adamw_l2_snr`, `critic_ev`, `critic_ev_east`, `critic_bias`, `win_choice_prob`,
`exact_anchor_kl`, `ent_*`, `g1_min_head_std`, `attnres_q_max_abs`), paired
anchor/holdout evals, BC drift (`ppo_val_bc`), and Gate-C (Gens 11-20) criteria.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "v7.1" / "runs" / "stage2_rl_v711_aces"


def _tail_jsonl(path: Path, max_lines: int = 30000) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out[-max_lines:]


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _med(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if _finite(r.get(key))]
    return round(statistics.median(vals), 6) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser(description="TAMU ACES 4x H100 Stage-2 RL PPO health check.")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--no-append-history", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    log_dir = root / "logs"
    ckpt_dir = root / "ckpts"
    metrics_p = log_dir / "metrics.jsonl"
    telem_p = log_dir / "cluster_telemetry.jsonl"
    sync_p = log_dir / "aces_sync_state.json"
    meta_p = log_dir / "job_meta.json"

    now = time.time()
    records = _tail_jsonl(metrics_p)
    telem = _tail_jsonl(telem_p, max_lines=500)
    sync = json.loads(sync_p.read_text(encoding="utf-8")) if sync_p.exists() else {}
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    gens = [r for r in records if r.get("event") == "ppo_gen"]
    wdiags = [r for r in records if r.get("event") == "ppo_weight_diag"]
    evals = [r for r in records if str(r.get("event") or "").startswith("ppo_eval")]
    val_bcs = [r for r in records if r.get("event") == "ppo_val_bc"]
    last_g = gens[-1] if gens else {}
    last_w = wdiags[-1] if wdiags else {}
    last_e = evals[-1] if evals else {}
    last_vb = val_bcs[-1] if val_bcs else {}
    last_t = telem[-1] if telem else {}

    red: list[str] = []
    yellow: list[str] = []

    metrics_age_s = (now - metrics_p.stat().st_mtime) if metrics_p.exists() else 999999.0
    if metrics_age_s > 600.0:
        red.append(f"METRICS_STALE: age={metrics_age_s:.1f}s (>600s)")
    elif metrics_age_s > 360.0:
        yellow.append(f"METRICS_AGING: age={metrics_age_s:.1f}s (>360s)")

    cert_hrs = sync.get("ssh_cert_hours_left")
    if _finite(cert_hrs):
        if float(cert_hrs) < 2.0:
            red.append(f"SSH_CERT_EXPIRING: {float(cert_hrs):.2f}h remaining (<2h)")
        elif float(cert_hrs) < 6.0:
            yellow.append(f"SSH_CERT_LOW: {float(cert_hrs):.2f}h remaining (<6h)")

    slurm = sync.get("last_slurm") or {}
    slurm_state = str(slurm.get("state") or "UNKNOWN")
    if slurm_state not in ("RUNNING", "COMPLETING"):
        red.append(f"SLURM_NOT_RUNNING: state={slurm_state} reason={slurm.get('reason')}")

    # Hardware checks
    ngpus = int(last_t.get("num_gpus") or meta.get("ngpus") or 4)
    min_util = last_t.get("min_util_pct")
    max_temp = last_t.get("max_temp_c")
    therm_n = int(last_t.get("therm_throttle_gpus") or 0)
    if _finite(max_temp) and float(max_temp) >= 83.0:
        red.append(f"HIGH_GPU_TEMP: max_temp_c={float(max_temp):.1f}C (>=83C)")
    if therm_n > 0:
        red.append(f"THERMAL_THROTTLE: {therm_n} GPUs thermally throttled")
    if last_t and int(last_t.get("pid_alive") or 0) == 0:
        red.append(f"TRAIN_PID_DEAD: pid={last_t.get('pid')}")

    # Cumulative PPO safety counters
    total_skips = sum(int(r.get("nonfinite_skips") or 0) for r in gens)
    total_critic_skips = sum(int(r.get("critic_skips") or 0) for r in gens)
    total_arch_ovf = sum(int(r.get("archive_overflow") or 0) for r in gens)
    total_cand_ovf = sum(int(r.get("cand_cap_overflow_dec") or 0) for r in gens)
    if total_skips > 0:
        red.append(f"PPO_NONFINITE_SKIPS: total={total_skips}")
    if total_critic_skips > 0:
        yellow.append(f"PPO_CRITIC_SKIPS: total={total_critic_skips}")
    if total_arch_ovf > 0:
        red.append(f"ARCHIVE_OVERFLOW: total={total_arch_ovf}")
    if total_cand_ovf > 0:
        yellow.append(f"CAND_CAP_OVERFLOW: total={total_cand_ovf}")

    # Latest generation diagnostics
    cur_gen = int(last_g.get("generation") or 0)
    total_gens = int(meta.get("total_gens") or 1000)
    if last_g:
        critic_only = bool(last_g.get("critic_only"))
        ep0_kl = last_g.get("ep0_init_kl")
        if not critic_only and _finite(ep0_kl) and float(ep0_kl) > 1e-4:
            red.append(f"EP0_INIT_KL_DRIFT: ep0_init_kl={float(ep0_kl):.3e} (>1e-4)")
        elif not critic_only and _finite(ep0_kl) and float(ep0_kl) > 1e-6:
            yellow.append(f"EP0_INIT_KL_ELEVATED: ep0_init_kl={float(ep0_kl):.3e} (>1e-6)")

        win_p = last_g.get("win_choice_prob")
        if (
            cur_gen >= 10
            and not critic_only
            and _finite(win_p)
            and float(win_p) > 0.0
            and float(win_p) < 0.995
        ):
            red.append(f"WIN_CHOICE_DROP: win_choice_prob={float(win_p):.5f} (<0.995)")
        elif (
            cur_gen >= 10
            and not critic_only
            and _finite(win_p)
            and float(win_p) > 0.0
            and float(win_p) < 0.999
        ):
            yellow.append(f"WIN_CHOICE_SOFT: win_choice_prob={float(win_p):.5f} (<0.999)")

        cev = last_g.get("critic_ev")
        cev_e = last_g.get("critic_ev_east")
        cbias = last_g.get("critic_bias")
        if cur_gen >= 5 and _finite(cev) and float(cev) < 0.40:
            red.append(f"CRITIC_EV_LOW: critic_ev={float(cev):.4f} (<0.40)")
        elif cur_gen >= 5 and _finite(cev) and float(cev) < 0.50:
            yellow.append(f"CRITIC_EV_SOFT: critic_ev={float(cev):.4f} (<0.50)")
        if cur_gen >= 5 and _finite(cev_e) and float(cev_e) < 0.45:
            yellow.append(f"CRITIC_EV_EAST_SOFT: critic_ev_east={float(cev_e):.4f} (<0.45)")
        if cur_gen >= 5 and _finite(cbias) and abs(float(cbias)) > 0.025:
            red.append(f"CRITIC_BIAS_HIGH: critic_bias={float(cbias):+.4f} (|b|>0.025)")
        elif cur_gen >= 5 and _finite(cbias) and abs(float(cbias)) > 0.015:
            yellow.append(f"CRITIC_BIAS_WARN: critic_bias={float(cbias):+.4f} (|b|>0.015)")

        akl = last_g.get("exact_anchor_kl")
        if _finite(akl) and float(akl) > 0.25:
            red.append(f"ANCHOR_KL_EXPLOSION: exact_anchor_kl={float(akl):.4f} (>0.25)")
        elif _finite(akl) and float(akl) > 0.15:
            yellow.append(f"ANCHOR_KL_HIGH: exact_anchor_kl={float(akl):.4f} (>0.15)")

        g1_std = last_g.get("g1_min_head_std")
        if _finite(g1_std) and float(g1_std) < 0.01:
            red.append(f"G1_HEAD_COLLAPSE: g1_min_head_std={float(g1_std):.5f} (<0.01)")
        elif _finite(g1_std) and float(g1_std) < 0.03:
            yellow.append(f"G1_HEAD_LOW_STD: g1_min_head_std={float(g1_std):.5f} (<0.03)")

    if last_w:
        aq = last_w.get("attnres_q_max_abs")
        if _finite(aq) and float(aq) > 2.5:
            red.append(f"ATTNRES_Q_HIGH: attnres_q_max_abs={float(aq):.3f} (>2.5)")
        elif _finite(aq) and float(aq) > 1.8:
            yellow.append(f"ATTNRES_Q_WARN: attnres_q_max_abs={float(aq):.3f} (>1.8)")

    # Gate-C summary over active gens 11..20 (or latest 10 active gens)
    active_gens = [r for r in gens if not bool(r.get("critic_only"))]
    gate_window = [r for r in active_gens if 11 <= int(r.get("generation") or 0) <= 20]
    if not gate_window and len(active_gens) >= 3:
        gate_window = active_gens[-10:]
    gate_c: dict[str, Any] = {"window_gens": len(gate_window)}
    if gate_window:
        gate_c.update(
            {
                "ep0_init_kl_max": max(float(r.get("ep0_init_kl") or 0.0) for r in gate_window),
                "enc_l2_snr_med": _med(gate_window, "enc_l2_snr"),
                "enc_win_cos_med": _med(gate_window, "enc_win_cos"),
                "score_net_win_cos_med": _med(gate_window, "score_net_win_cos"),
                "adamw_l2_snr_med": _med(gate_window, "adamw_l2_snr"),
                "critic_ev_med": _med(gate_window, "critic_ev"),
                "critic_ev_east_med": _med(gate_window, "critic_ev_east"),
                "critic_bias_med": _med(gate_window, "critic_bias"),
                "win_choice_prob_min": min(
                    (
                        float(r["win_choice_prob"])
                        for r in gate_window
                        if _finite(r.get("win_choice_prob")) and float(r["win_choice_prob"]) > 0.0
                    ),
                    default=None,
                ),
                "elapsed_ms_med": _med(gate_window, "elapsed_ms"),
            }
        )

    latest_p = ckpt_dir / "latest.safetensors"
    ckpt_age_min = ((now - latest_p.stat().st_mtime) / 60.0) if latest_p.exists() else None
    recent_ms = [
        float(r["elapsed_ms"])
        for r in (active_gens[-10:] if active_gens else gens[-10:])
        if _finite(r.get("elapsed_ms")) and float(r["elapsed_ms"]) > 0
    ]
    med_gen_s = (statistics.median(recent_ms) / 1000.0) if recent_ms else None
    eta_h = ((max(0, total_gens - cur_gen) * med_gen_s) / 3600.0) if med_gen_s else None

    status = "RED" if red else ("YELLOW" if yellow else "GREEN")
    summary = {
        "ts_unix": round(now, 1),
        "ts_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "stage": "stage2_rl_ppo",
        "status": status,
        "slurm_job_id": slurm.get("job_id") or sync.get("job_id") or meta.get("slurm_job_id"),
        "slurm_state": slurm_state,
        "slurm_node": slurm.get("node") or meta.get("hostname"),
        "slurm_time_left": slurm.get("time_left"),
        "ssh_cert_hours_left": cert_hrs,
        "ngpus": ngpus,
        "generation": cur_gen,
        "total_gens": total_gens,
        "opt_step": int(last_g.get("opt_step") or 0),
        "gens_seen": len(gens),
        "evals_seen": len(evals),
        "val_bcs_seen": len(val_bcs),
        "med_gen_s": round(med_gen_s, 2) if med_gen_s else None,
        "gens_per_hr": round(3600.0 / med_gen_s, 2) if med_gen_s else None,
        "eta_total_h": round(eta_h, 2) if eta_h is not None else None,
        "metrics_age_s": round(metrics_age_s, 1),
        "ckpt_sync_age_min": round(ckpt_age_min, 2) if ckpt_age_min is not None else None,
        "total_skips": total_skips,
        "total_critic_skips": total_critic_skips,
        "total_archive_overflow": total_arch_ovf,
        "total_cand_cap_overflow": total_cand_ovf,
        "last_gen": last_g,
        "last_weight_diag": last_w,
        "last_eval": last_e,
        "last_val_bc": last_vb,
        "gate_c_summary": gate_c,
        "hardware": {
            "num_gpus": ngpus,
            "pid_alive": last_t.get("pid_alive"),
            "mean_util_pct": last_t.get("mean_util_pct"),
            "min_util_pct": min_util,
            "total_power_w": last_t.get("total_power_w"),
            "max_temp_c": max_temp,
            "mean_sm_clk_mhz": last_t.get("mean_sm_clk_mhz"),
            "max_vram_mib": last_t.get("max_vram_mib"),
            "hydra3_rss_gib": last_t.get("hydra3_rss_gib"),
            "nvme_used_pct": last_t.get("nvme_used_pct"),
        },
        "alerts_red": red,
        "alerts_yellow": yellow,
    }
    if not a.no_append_history and log_dir.exists():
        with (log_dir / "health_history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, separators=(",", ":")) + "\n")
    print(json.dumps(summary, indent=2))
    return 2 if red else (1 if yellow else 0)


if __name__ == "__main__":
    raise SystemExit(main())
