#!/usr/bin/env python3
"""30-minute TAMU ACES 1x/4x H100 Stage-1 BC Health & Anomaly Watchdog.

Inspects locally mirrored ACES files under v7.1/runs/stage1_bc_v711_aces/
(metrics.jsonl, cluster_telemetry.jsonl, aces_sync_state.json, ckpts/) so it runs
in <1s without blocking or racing with remote_clearml_bridge.py.

Detects hardware, sync, numerics, optimization, critic/belief drift, entropy
collapse, weight swell, dead G1 heads, and train-vs-val divergence, and logs
each check to logs/health_history.jsonl for full provenance.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "v7.1" / "runs" / "stage1_bc_v711_aces"
TARGET_PHASE1A_DECISIONS = 1_787_783_884  # ADR-021 clean Stage-1A handoff (opt_step=510071)
TARGET_PHASE1B_DECISIONS = (
    1_787_783_884 + 175_000 * 4096
)  # 2,504,583,884 total Stage-1A + 1B decisions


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
    ap = argparse.ArgumentParser(description="TAMU ACES 1x/4x H100 Stage-1 BC health check.")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--expected-dps-per-gpu", type=float, default=24000.0)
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

    chunks = [r for r in records if r.get("event") == "bc_chunk"]
    vals = [r for r in records if r.get("event") in ("bc_val", "bc_eval")]
    ckpt_evs = [r for r in records if r.get("event") == "checkpoint_synced"]
    last_c = chunks[-1] if chunks else {}
    last_v = vals[-1] if vals else {}
    last_t = telem[-1] if telem else {}

    red: list[str] = []
    yellow: list[str] = []

    metrics_age_s = (now - metrics_p.stat().st_mtime) if metrics_p.exists() else 999999.0
    if metrics_age_s > 240.0:
        red.append(f"METRICS_STALE: age={metrics_age_s:.1f}s (>240s)")
    elif metrics_age_s > 120.0:
        yellow.append(f"METRICS_AGING: age={metrics_age_s:.1f}s (>120s)")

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
    ngpus = int(last_t.get("num_gpus") or meta.get("ngpus") or 1)
    min_util = last_t.get("min_util_pct")
    max_temp = last_t.get("max_temp_c")
    total_pwr = last_t.get("total_power_w")
    therm_n = int(last_t.get("therm_throttle_gpus") or 0)
    if _finite(min_util) and float(min_util) < 75.0:
        yellow.append(f"LOW_GPU_UTIL: min_gpu_util={float(min_util):.1f}% (<75%)")
    if _finite(max_temp) and float(max_temp) >= 83.0:
        red.append(f"HIGH_GPU_TEMP: max_temp_c={float(max_temp):.1f}C (>=83C)")
    if therm_n > 0:
        red.append(f"THERMAL_THROTTLE: {therm_n} GPUs thermally throttled")
    if last_t and int(last_t.get("pid_alive") or 0) == 0:
        red.append(f"TRAIN_PID_DEAD: pid={last_t.get('pid')}")

    # Checkpoint mirror freshness
    latest_p = ckpt_dir / "latest.safetensors"
    ckpt_age_min = (now - latest_p.stat().st_mtime) / 60.0 if latest_p.exists() else 999.0
    if len(chunks) >= 45 and ckpt_age_min > 20.0:
        yellow.append(f"CKPT_MIRROR_STALE: latest={ckpt_age_min:.1f}m (>20m)")

    # Numerics, NaNs, skips, overflows, grad norms, clip fraction, loss spikes
    total_skips = sum(int(r.get("skips", 0) or 0) for r in chunks)
    total_ov = sum(int(r.get("overflows", 0) or 0) for r in chunks)
    if total_skips > 0:
        red.append(f"NONFINITE_SKIPS: total={total_skips}")
    if total_ov > 0:
        red.append(f"CAND_OVERFLOWS: total={total_ov}")

    recent = chunks[-20:]
    prev = chunks[-60:-20] if len(chunks) >= 40 else []
    for k in ("ce", "entropy", "val_loss", "b1_loss", "b2a_loss", "b2b_loss", "grad_norm"):
        for r in recent:
            if k in r and not _finite(r.get(k)):
                red.append(f"NONFINITE_METRIC: {k}={r.get(k)} at step={r.get('opt_step')}")
                break

    recent_dps = [float(r["dec_per_s"]) for r in recent if _finite(r.get("dec_per_s"))]
    med_dps = statistics.median(recent_dps) if recent_dps else 0.0
    exp_dps = a.expected_dps_per_gpu * max(1, ngpus) * (0.90 if ngpus >= 4 else 1.0)
    if len(recent_dps) >= 5 and med_dps < exp_dps * 0.78:
        yellow.append(
            f"THROUGHPUT_LOW: median_dps={med_dps:.0f} (<78% of {exp_dps:.0f} for {ngpus}xGPU)"
        )

    recent_gn = [float(r["grad_norm"]) for r in recent if _finite(r.get("grad_norm"))]
    recent_gn_max = [float(r["grad_norm_max"]) for r in recent if _finite(r.get("grad_norm_max"))]
    recent_clip = [float(r["grad_clip_frac"]) for r in recent if _finite(r.get("grad_clip_frac"))]
    max_gn = max(recent_gn) if recent_gn else 0.0
    max_gn_step = max(recent_gn_max) if recent_gn_max else max_gn
    med_clip = statistics.median(recent_clip) if recent_clip else 0.0
    opt_step_cur = int(last_c.get("opt_step") or sync.get("current_opt_step") or 0)
    if max_gn > 50.0 or (opt_step_cur >= 1500 and max_gn > 2.5):
        red.append(f"GRAD_NORM_SPIKE: max_recent_mean={max_gn:.4f} (step={opt_step_cur})")
    elif opt_step_cur >= 1500 and max_gn > 1.5:
        yellow.append(f"GRAD_NORM_ELEVATED: max_recent_mean={max_gn:.4f} (step={opt_step_cur})")
    if opt_step_cur >= 1500 and med_clip > 0.25:
        red.append(f"GRAD_CLIP_HEAVY: median_clip_frac={med_clip:.3f} (>0.25)")
    elif opt_step_cur >= 1500 and med_clip > 0.10:
        yellow.append(f"GRAD_CLIP_ELEVATED: median_clip_frac={med_clip:.3f} (>0.10)")

    med_ce = _med(recent, "ce")
    med_ent = _med(recent, "entropy")
    med_vl = _med(recent, "val_loss")
    med_b1 = _med(recent, "b1_loss")
    med_b2a = _med(recent, "b2a_loss")
    med_b2b = _med(recent, "b2b_loss")
    if med_ent is not None and len(chunks) > 30:
        if med_ent < 0.12:
            red.append(f"ENTROPY_COLLAPSE: median_entropy={med_ent:.4f} (<0.12)")
        elif med_ent > 2.5:
            red.append(f"ENTROPY_EXPLOSION: median_entropy={med_ent:.4f} (>2.5)")
    if prev and med_ce is not None:
        prev_ce = _med(prev, "ce")
        if prev_ce is not None and med_ce > prev_ce + 0.15:
            red.append(f"TRAIN_CE_SPIKE: {prev_ce:.4f} -> {med_ce:.4f} (+{med_ce - prev_ce:.4f})")
    if prev and med_vl is not None:
        prev_vl = _med(prev, "val_loss")
        if prev_vl is not None and med_vl > prev_vl + 0.20:
            yellow.append(f"TRAIN_VAL_LOSS_SPIKE: {prev_vl:.4f} -> {med_vl:.4f}")

    # Validation & v7.1.1 anti-collapse / anti-echo canaries
    val_summary: dict[str, Any] = {}
    if last_v:
        val_summary = {k: v for k, v in last_v.items() if k not in ("event",)}
        g1_dead = int(last_v.get("g1_dead_heads") or 0)
        g1_min_std = last_v.get("g1_min_head_std")
        if _finite(g1_min_std) and float(g1_min_std) < 0.01:
            red.append(f"G1_HEAD_COLLAPSED: g1_min_head_std={float(g1_min_std):.4f} (<0.01)")
        elif g1_dead > 0:
            if _finite(g1_min_std) and float(g1_min_std) >= 0.03:
                if g1_dead >= 4:
                    yellow.append(
                        f"G1_SPARSE_HEADS: {g1_dead} heads mu<0.05/mu>0.95 (min_std={float(g1_min_std):.4f} active)"
                    )
            else:
                red.append(f"G1_DEAD_HEADS: {g1_dead} (min_std={g1_min_std})")
        lmax = last_v.get("val_logit_max_abs")
        if _finite(lmax) and float(lmax) > 18.0:
            yellow.append(f"VAL_LOGIT_MAX_ABS: {float(lmax):.2f} (>18.0)")
        wrms = last_v.get("w2d_max_rms")
        if _finite(wrms):
            if float(wrms) > 0.30:
                red.append(f"W2D_MAX_RMS_CRITICAL: {float(wrms):.4f} (>0.30)")
            elif float(wrms) > 0.20:
                yellow.append(f"W2D_MAX_RMS_HIGH: {float(wrms):.4f} (>0.20)")

        # Best-vs-latest validation regression checks
        v_ces = [float(v["val_ce"]) for v in vals if _finite(v.get("val_ce"))]
        v_vls = [float(v["val_value_loss"]) for v in vals if _finite(v.get("val_value_loss"))]
        if v_ces and _finite(last_v.get("val_ce")):
            best_vce = min(v_ces)
            cur_vce = float(last_v["val_ce"])
            val_summary["best_val_ce"] = round(best_vce, 6)
            if cur_vce > best_vce + 0.05:
                red.append(f"VAL_CE_REGRESSION: cur={cur_vce:.4f} vs best={best_vce:.4f}")
            elif cur_vce > best_vce + 0.02:
                yellow.append(f"VAL_CE_DRIFT: cur={cur_vce:.4f} vs best={best_vce:.4f}")
        if v_vls and _finite(last_v.get("val_value_loss")):
            best_vvl = min(v_vls)
            cur_vvl = float(last_v["val_value_loss"])
            val_summary["best_val_value_loss"] = round(best_vvl, 6)
            if cur_vvl > best_vvl + 0.08:
                red.append(f"CRITIC_VAL_REGRESSION: cur={cur_vvl:.4f} vs best={best_vvl:.4f}")
            elif cur_vvl > best_vvl + 0.04:
                yellow.append(f"CRITIC_VAL_DRIFT: cur={cur_vvl:.4f} vs best={best_vvl:.4f}")

        # Critic & B2b kyoku-echo / overfitting gap checks
        if med_vl is not None and _finite(last_v.get("val_value_loss")):
            c_gap = float(last_v["val_value_loss"]) - med_vl
            val_summary["critic_val_minus_train"] = round(c_gap, 5)
            if len(chunks) > 200 and c_gap > 0.25:
                yellow.append(f"CRITIC_OVERFIT_GAP: val-train={c_gap:+.4f} (>0.25)")
        if med_b2b is not None and _finite(last_v.get("val_b2b_loss")):
            b2b_gap = float(last_v["val_b2b_loss"]) - med_b2b
            val_summary["b2b_val_minus_train"] = round(b2b_gap, 5)
            if len(chunks) > 200 and b2b_gap > 0.025:
                red.append(f"B2B_KYOKU_ECHO_RED: val-train={b2b_gap:+.4f} (>0.025)")
            elif len(chunks) > 200 and b2b_gap > 0.015:
                yellow.append(f"B2B_KYOKU_ECHO_YELLOW: val-train={b2b_gap:+.4f} (>0.015)")

        # Per-module weight swell checks anchored after AdamW rotational equilibrium relaxation
        # (tau = 1/(lr*wd) = 62,500 steps -> 2*tau = 125,000 steps). Before 125k, absolute
        # w2d_max_rms (>0.20 / >0.30) + slope acceleration check guard against true runaway swell.
        post_eq_vals = [v for v in vals if int(v.get("opt_step") or 0) >= 125000]
        if len(post_eq_vals) >= 2:
            v0 = post_eq_vals[0]
            val_summary["weight_swell_anchor_step"] = int(v0.get("opt_step") or 0)
            for k in ("w2d_critic_l2", "w2d_belief_l2", "w2d_scorer_l2", "w2d_enc_l2"):
                b, c = v0.get(k), last_v.get(k)
                if _finite(b) and _finite(c) and float(b) > 0:
                    pct = 100.0 * (float(c) - float(b)) / float(b)
                    val_summary[f"{k}_pct_vs_anchor"] = round(pct, 2)
                    if pct > 35.0:
                        red.append(
                            f"WEIGHT_SWELL_RED: {k} +{pct:.1f}% vs step {v0.get('opt_step')} ({float(b):.1f}->{float(c):.1f})"
                        )
                    elif pct > 20.0:
                        yellow.append(
                            f"WEIGHT_SWELL_YELLOW: {k} +{pct:.1f}% vs step {v0.get('opt_step')} ({float(b):.1f}->{float(c):.1f})"
                        )
        # Early slope-acceleration guard (step >= 20,000): healthy AdamW relaxation strictly decelerates.
        late_vals = [v for v in vals if int(v.get("opt_step") or 0) >= 20000]
        if len(late_vals) >= 5:
            e_recent = float(late_vals[-1].get("w2d_enc_l2") or 0) - float(
                late_vals[-3].get("w2d_enc_l2") or 0
            )
            e_prev = float(late_vals[-3].get("w2d_enc_l2") or 0) - float(
                late_vals[-5].get("w2d_enc_l2") or 0
            )
            val_summary["w2d_enc_l2_2eval_delta"] = round(e_recent, 3)
            if e_prev > 1.0 and e_recent > e_prev * 1.5 and e_recent > 15.0:
                yellow.append(
                    f"WEIGHT_NORM_ACCELERATING: w2d_enc_l2 2-eval delta {e_prev:.2f}->{e_recent:.2f}"
                )

    opt_step = int(last_c.get("opt_step") or sync.get("current_opt_step") or 0)
    decs_seen = int(last_c.get("decisions_seen") or 0)
    rem_decs = max(0, TARGET_PHASE1A_DECISIONS - decs_seen)
    eta_h = (rem_decs / med_dps / 3600.0) if med_dps > 0 else None
    progress_pct = round(100.0 * decs_seen / float(TARGET_PHASE1A_DECISIONS), 2)
    s1b_span = float(TARGET_PHASE1B_DECISIONS - TARGET_PHASE1A_DECISIONS)
    rem_1b_decs = max(0, TARGET_PHASE1B_DECISIONS - decs_seen)
    eta_1b_h = (rem_1b_decs / med_dps / 3600.0) if med_dps > 0 else None
    progress_1b_pct = round(100.0 * max(0.0, decs_seen - TARGET_PHASE1A_DECISIONS) / s1b_span, 2)
    last_steps = int(last_c.get("steps") or 0)
    last_decs = int(last_c.get("decisions") or 0)
    b_eff_cur = (
        round(last_decs / last_steps)
        if last_steps > 0 and last_decs > 0
        else int(meta.get("global_batch") or 2048)
    )

    status = "RED" if red else ("YELLOW" if yellow else "GREEN")
    report = {
        "ts_unix": round(now, 1),
        "ts_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "slurm_job_id": sync.get("job_id") or meta.get("slurm_job_id"),
        "slurm_state": slurm_state,
        "slurm_node": slurm.get("node") or meta.get("hostname"),
        "slurm_time_left": slurm.get("time_left"),
        "ssh_cert_hours_left": cert_hrs,
        "ngpus": ngpus,
        "b_eff": b_eff_cur,
        "opt_step": opt_step,
        "chunks_seen": len(chunks),
        "evals_seen": len(vals),
        "decisions_seen": decs_seen,
        "progress_phase1a_pct": progress_pct,
        "progress_phase1b_pct": progress_1b_pct,
        "median_dec_per_s": round(med_dps, 1),
        "eta_phase1a_hours": round(eta_h, 2) if eta_h is not None else None,
        "eta_phase1b_total_hours": round(eta_1b_h, 2) if eta_1b_h is not None else None,
        "metrics_age_s": round(metrics_age_s, 1),
        "ckpt_sync_age_min": round(ckpt_age_min, 2),
        "ckpts_synced_count": len(ckpt_evs),
        "skips": total_skips,
        "overflows": total_ov,
        "train_recent": {
            "lr": last_c.get("lr"),
            "ce": med_ce,
            "entropy": med_ent,
            "val_loss": med_vl,
            "b1_loss": med_b1,
            "b2a_loss": med_b2a,
            "b2b_loss": med_b2b,
            "grad_norm_med": _med(recent, "grad_norm"),
            "grad_norm_max_recent": round(max_gn, 5),
            "grad_norm_step_peak": round(max_gn_step, 5),
            "grad_clip_frac_med": round(med_clip, 5),
        },
        "last_val": val_summary,
        "hardware": {
            "num_gpus": last_t.get("num_gpus"),
            "pid_alive": last_t.get("pid_alive"),
            "mean_util_pct": last_t.get("mean_util_pct"),
            "min_util_pct": min_util,
            "total_power_w": total_pwr,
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
            fh.write(json.dumps(report, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=2))
    return 2 if status == "RED" else (1 if status == "YELLOW" else 0)


if __name__ == "__main__":
    raise SystemExit(main())
