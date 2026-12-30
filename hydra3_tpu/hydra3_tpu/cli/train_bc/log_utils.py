"""Metrics materialization and JSONL/console logging for BC training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax

from hydra3_tpu.cli.train_bc.io_utils import _append_jsonl

PQ_METRIC_KEYS = ("q_ce", "q_mse", "v_ce", "v_hlg", "critic_gn", "critic_nf")


def accumulate_nf_metric(
    acc: jax.Array | None,
    m_dev: dict[str, jax.Array] | None,
    key: str,
) -> jax.Array | None:
    """Asynchronously sum a scalar device nonfinite flag across a logging window."""
    if m_dev is None or key not in m_dev:
        return acc
    val = m_dev[key]
    return val if acc is None else (acc + val)


def materialize_metrics(
    m_dev: dict[str, jax.Array],
    pq_m_dev: dict[str, jax.Array] | None,
    *,
    compact_privq: bool,
    last_pq_host: dict[str, float],
    win_actor_nf_dev: jax.Array | None = None,
    win_critic_nf_dev: jax.Array | None = None,
) -> dict[str, float]:
    """Move device metrics to host and merge the last stamped compact-PrivQ metric block."""
    pq_src = pq_m_dev if (compact_privq and pq_m_dev is not None) else None
    m_raw, pq_raw_m, win_a_nf, win_c_nf = jax.device_get(
        (m_dev, pq_src, win_actor_nf_dev, win_critic_nf_dev)
    )
    m_host = {k: float(v) for k, v in m_raw.items()}
    if pq_raw_m is not None:
        for pk in PQ_METRIC_KEYS:
            if pk in pq_raw_m:
                last_pq_host[pk] = float(pq_raw_m[pk])
    if compact_privq:
        for pk in PQ_METRIC_KEYS:
            if pk != "critic_nf":
                m_host[pk] = last_pq_host[pk]
        if win_c_nf is not None:
            m_host["critic_nf"] = float(win_c_nf)
        elif pq_raw_m is not None and "critic_nf" in pq_raw_m:
            m_host["critic_nf"] = float(pq_raw_m["critic_nf"])
        else:
            m_host["critic_nf"] = 0.0
        last_pq_host["critic_nf"] = m_host["critic_nf"]
    elif win_c_nf is not None:
        m_host["critic_nf"] = float(win_c_nf)
    if win_a_nf is not None:
        m_host["actor_nf"] = float(win_a_nf)
    return m_host


def emit_log_record(
    *,
    metrics_path: Path,
    ctx: dict[str, Any],
    m_host: dict[str, float],
    val_res: dict[str, float] | None,
    now: float,
    t_run_start: float,
    t_window_start: float,
) -> None:
    """Print one step summary line and append its structured record to `metrics.jsonl`."""
    elapsed_s = max(now - t_run_start, 1.0e-6)
    win_s = max(now - t_window_start, 1.0e-6)
    win_steps_f = float(max(1, int(ctx["window_steps"])))
    overall_dps = float(ctx["total_decisions"]) / elapsed_s
    win_dps = float(ctx["window_decisions"]) / win_s
    raw_win_dps = float(ctx["window_raw_decisions"]) / win_s
    step_ms = (win_s * 1.0e3) / win_steps_f
    avg_rust_ms = float(ctx["window_rust_ms"]) / win_steps_f
    avg_enc_ms = float(ctx["window_encode_ms"]) / win_steps_f
    avg_h2d_ms = float(ctx["window_h2d_ms"]) / win_steps_f
    avg_host_wait_ms = float(ctx["window_host_wait_ms"]) / win_steps_f
    mm_rate = (
        float(ctx["window_mismatches"]) / float(ctx["window_decisions"])
        if int(ctx["window_decisions"]) > 0
        else 0.0
    )
    ev_trunc_rate = (
        float(ctx["window_ev_trunc"]) / float(ctx["window_decisions"])
        if int(ctx["window_decisions"]) > 0
        else 0.0
    )
    val_str = ""
    if val_res is not None:
        val_str = (
            f" | val_ce={val_res['val_ce']:.4f} val_top1={val_res['val_top1']:.3f} "
            f"val_q_ce={val_res['val_q_ce']:.4f} val_v_ce={val_res['val_v_ce']:.4f}"
        )
    print(
        f"[bc-tpu step={ctx['step']}] dec={ctx['total_decisions']} "
        f"({win_dps:.0f} win / {overall_dps:.0f} avg dec/s, "
        f"raw={raw_win_dps:.0f}/s, {step_ms:.1f}ms/step) "
        f"hw={avg_host_wait_ms:.2f}ms pq_st={ctx['privq_steps_done']} "
        f"ce={m_host['ce']:.4f} top1={m_host['top1']:.3f} top3={m_host['top3']:.3f} "
        f"ent={m_host['ent']:.3f} q_ce={m_host['q_ce']:.4f} v_ce={m_host['v_ce']:.4f} "
        f"b1={m_host['b1']:.4f} b2={m_host['b2']:.4f} mm={mm_rate:.5f} "
        f"gn={m_host['actor_gn']:.2f}/{m_host['critic_gn']:.2f} "
        f"lr={ctx['cur_a_lr']:.2e}{val_str}",
        flush=True,
    )
    rec: dict[str, Any] = {
        "step": int(ctx["step"]),
        "decisions": int(ctx["total_decisions"]),
        "raw_decisions": int(ctx["total_raw_decisions"]),
        "decisions_per_sec": round(overall_dps, 2),
        "window_dec_per_sec": round(win_dps, 2),
        "raw_window_dec_per_sec": round(raw_win_dps, 2),
        "step_ms": round(step_ms, 3),
        "rust_ms": round(avg_rust_ms, 3),
        "encode_ms": round(avg_enc_ms, 3),
        "h2d_ms": round(avg_h2d_ms, 3),
        "host_wait_ms": round(avg_host_wait_ms, 3),
        "privq_steps": int(ctx["privq_steps_done"]),
        "privq_mismatches": int(ctx["pq_mismatches"]),
        "actor_lr": float(ctx["cur_a_lr"]),
        "critic_lr": float(ctx["cur_q_lr"]),
        "train_ce": m_host["ce"],
        "train_smooth_ce": m_host["smooth_ce"],
        "train_top1": m_host["top1"],
        "train_top3": m_host["top3"],
        "train_ent": m_host["ent"],
        "train_b1": m_host["b1"],
        "train_b2": m_host["b2"],
        "train_cand_target": m_host["cand_target"],
        "train_q_ce": m_host["q_ce"],
        "train_q_mse": m_host["q_mse"],
        "train_v_ce": m_host["v_ce"],
        "train_v_hlg": m_host["v_hlg"],
        "action_mismatches": int(ctx["total_mismatches"]),
        "action_mismatch_rate": mm_rate,
        "ev_trunc_rate": ev_trunc_rate,
        "actor_grad_norm": m_host["actor_gn"],
        "critic_grad_norm": m_host["critic_gn"],
        "actor_nonfinite": m_host["actor_nf"],
        "critic_nonfinite": m_host["critic_nf"],
        "val_ce": val_res["val_ce"] if val_res is not None else None,
        "val_top1": val_res["val_top1"] if val_res is not None else None,
        "val_top3": val_res["val_top3"] if val_res is not None else None,
        "val_ent": val_res["val_ent"] if val_res is not None else None,
        "val_q_ce": val_res["val_q_ce"] if val_res is not None else None,
        "val_q_mse": val_res["val_q_mse"] if val_res is not None else None,
        "val_v_ce": val_res["val_v_ce"] if val_res is not None else None,
        "val_v_hlg": val_res["val_v_hlg"] if val_res is not None else None,
        "val_critic_score": (val_res["val_critic_score"] if val_res is not None else None),
    }
    _append_jsonl(metrics_path, rec)
