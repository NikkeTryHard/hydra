"""Tail-window SWA snapshot scheduling, FP64 checkpoint averaging, and active-row budget masking."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np
from safetensors import safe_open as st_safe_open

from hydra3_tpu.cli.train_bc.checkpoint import save_swa_snapshot_checkpoint
from hydra3_tpu.cli.train_bc.io_utils import _append_jsonl
from hydra3_tpu.cli.train_bc.loader import (
    fetch_next_device_batch,
    host_dict_to_device_batch,
)
from hydra3_tpu.cli.train_bc.types import (
    BcBatch,
    BcTrainConfig,
    _PrefetchedActorBatch,
)
from hydra3_tpu.config import TpuKernelConfig, V72ModelConfig
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    save_safetensors_numpy,
)

_SWA_COMPAT_BOOL_KEYS: tuple[str, ...] = ("enable_scorer_pre_rmsnorm", "scorer_fp32_head")
_SWA_COMPAT_META_KEYS: tuple[str, ...] = (
    "enable_scorer_pre_rmsnorm",
    "scorer_fp32_head",
    "hlgauss_mode",
)


def _norm_swa_compat_meta(meta: dict[str, str]) -> dict[str, str]:
    """Normalize SWA compatibility metadata keys to canonical strings for fail-closed checks."""
    out: dict[str, str] = {}
    for key in _SWA_COMPAT_BOOL_KEYS:
        raw = str(meta.get(key, "")).strip().lower()
        if raw in ("", "0", "false", "no"):
            out[key] = "false"
        elif raw in ("1", "true", "yes"):
            out[key] = "true"
        else:
            out[key] = raw
    raw_hlg = str(meta.get("hlgauss_mode", "")).strip().lower()
    out["hlgauss_mode"] = raw_hlg if raw_hlg else "legacy_24k"
    return out


def resolve_cand_overflow_total(pf: Any, batch_cand_overflow_sum: int) -> int:
    """Return cumulative candidate-overflow count from `pf.cand_overflow_total()` or batch sums."""
    tot_fn = getattr(pf, "cand_overflow_total", None) if pf is not None else None
    return int(tot_fn()) if callable(tot_fn) else int(batch_cand_overflow_sum)


def format_bc_startup_banner(
    *,
    kcfg: TpuKernelConfig,
    backend: str,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    n_actor_params: int,
    n_privq_params: int,
    compact_privq: bool,
    eff_privq_bs: int,
    args: argparse.Namespace,
    eff_rust_workers: int,
    eff_encode_workers: int,
    train_games: int,
    val_games: int,
    sched_total_steps: int,
) -> str:
    """Format the single-line Human BC startup configuration banner."""
    return (
        f"[bc-tpu-v72] platform={kcfg.platform} chip={kcfg.chip_name} backend={backend} "
        f"actor={actor_cfg.preset}({n_actor_params}) "
        f"privq={privq_cfg.preset if bc_cfg.train_privq else 'off'}({n_privq_params}) "
        f"wire=v{bc_cfg.wire_version} ev={bc_cfg.max_events} "
        f"B={bc_cfg.batch_size}x{bc_cfg.grad_accum}={bc_cfg.global_batch} "
        f"compact_privq={int(compact_privq)} privq_B={eff_privq_bs} "
        f"drop_forced={int(bool(args.drop_forced))} "
        f"opt={bc_cfg.opt_mode} pure_v={int(bc_cfg.pure_v_mode)} "
        f"s3={int(actor_cfg.enable_s3_equiv)} dgb={int(actor_cfg.directed_graph_bias)} "
        f"cd={int(actor_cfg.enable_cand_direct)} "
        f"sc_rms={int(actor_cfg.enable_scorer_pre_rmsnorm)} "
        f"sc_fp32={int(actor_cfg.scorer_fp32_head)} "
        f"retro={int(actor_cfg.retro_event_pool)} "
        f"retro_res={int(actor_cfg.retro_event_residual)} "
        f"assign4x4={int(privq_cfg.uses_critic_assign4x4)} "
        f"readout={actor_cfg.readout_mode}({actor_cfg.readout_tile_slots}) "
        f"aug={int(args.augment_mode)} fact_a={int(bc_cfg.privq_factorization_a)} "
        f"workers={eff_rust_workers}+{eff_encode_workers} "
        f"train_games={train_games} val_games={val_games} sched_steps={sched_total_steps}"
    )


def emit_bc_log_record(
    *,
    metrics_path: Path,
    ctx: dict[str, Any],
    m_host: dict[str, float],
    val_res: dict[str, float] | None,
    now: float,
    t_run_start: float,
    t_window_start: float,
) -> None:
    """Print one step summary line and append its `metrics.jsonl` record with `cand_overflow_count`."""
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
    win_dec = int(ctx["window_decisions"])
    mm_rate = float(ctx["window_mismatches"]) / float(win_dec) if win_dec > 0 else 0.0
    ev_trunc_rate = float(ctx["window_ev_trunc"]) / float(win_dec) if win_dec > 0 else 0.0
    cand_ovf = int(ctx.get("cand_overflow_count", 0))
    val_str = (
        f" | val_ce={val_res['val_ce']:.4f} val_top1={val_res['val_top1']:.3f} "
        f"val_q_ce={val_res['val_q_ce']:.4f} val_v_ce={val_res['val_v_ce']:.4f}"
        if val_res is not None
        else ""
    )
    print(
        f"[bc-tpu step={ctx['step']}] dec={ctx['total_decisions']} "
        f"({win_dps:.0f} win / {overall_dps:.0f} avg dec/s, "
        f"raw={raw_win_dps:.0f}/s, {step_ms:.1f}ms/step) "
        f"hw={avg_host_wait_ms:.2f}ms pq_st={ctx['privq_steps_done']} "
        f"ce={m_host['ce']:.4f} top1={m_host['top1']:.3f} top3={m_host['top3']:.3f} "
        f"ent={m_host['ent']:.3f} q_ce={m_host['q_ce']:.4f} v_ce={m_host['v_ce']:.4f} "
        f"b1={m_host['b1']:.4f} b2={m_host['b2']:.4f} mm={mm_rate:.5f} ovf={cand_ovf} "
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
        "cand_overflow_count": cand_ovf,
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
        "val_critic_score": val_res["val_critic_score"] if val_res is not None else None,
    }
    _append_jsonl(metrics_path, rec)


def compute_partial_batch_lr_scale(active_in_batch: int, global_batch: int) -> float:
    """Return LR scale `min(1.0, active_in_batch / global_batch)` for partial tail batches."""
    gb = int(global_batch)
    act = int(active_in_batch)
    if gb <= 0 or act <= 0:
        return 0.0
    return 1.0 if act >= gb else float(act) / float(gb)


def mask_excess_active_rows(
    actor_weight_f32: np.ndarray,
    critic_mask_f32: np.ndarray | None,
    remaining_active: int,
) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
    """Zero excess tail rows in `actor_weight_f32` (and `critic_mask_f32`) to fit `remaining_active`.

    Returns `(actor_weight_out, critic_mask_out, kept_active, hit_cap)` without mutating caller
    buffers in place. Active rows are defined by `actor_weight_f32 > 0.0`.
    """
    aw = np.asarray(actor_weight_f32)
    rem = int(remaining_active)
    active_idx = np.flatnonzero(aw > 0.0)
    batch_active = int(active_idx.size)
    if rem <= 0:
        cm_zero = (
            np.zeros_like(np.asarray(critic_mask_f32)) if critic_mask_f32 is not None else None
        )
        return np.zeros_like(aw), cm_zero, 0, True
    if batch_active <= rem:
        return actor_weight_f32, critic_mask_f32, batch_active, batch_active == rem
    cut = int(active_idx[rem - 1]) + 1
    aw_out = np.array(aw, copy=True)
    aw_out[cut:] = 0.0
    cm_out: np.ndarray | None = None
    if critic_mask_f32 is not None:
        cm_out = np.array(np.asarray(critic_mask_f32), copy=True)
        cm_out[cut:] = 0.0
    return aw_out, cm_out, rem, True


def fetch_next_device_batch_budgeted(
    step_idx_0: int,
    *,
    args: argparse.Namespace,
    max_steps: int,
    max_active_decisions: int,
    total_decisions: int,
    synth_dev_slots: list[BcBatch],
    synth_ev_trunc_counts: list[int],
    pf: Any,
    bc_cfg: BcTrainConfig,
    actor_cfg: V72ModelConfig,
    actor_bc_cfg: BcTrainConfig,
    device: jax.Device,
) -> tuple[_PrefetchedActorBatch | None, bool]:
    """Fetch next batch and mask excess tail rows before H2D when `max_active_decisions > 0`."""
    cap = int(max_active_decisions)
    if args.synthetic_bench and cap <= 0:
        pkt = fetch_next_device_batch(
            step_idx_0,
            args=args,
            max_steps=max_steps,
            synth_dev_slots=synth_dev_slots,
            synth_ev_trunc_counts=synth_ev_trunc_counts,
            pf=pf,
            bc_cfg=bc_cfg,
            actor_cfg=actor_cfg,
            actor_bc_cfg=actor_bc_cfg,
            device=device,
        )
        return pkt, False

    remaining = cap - int(total_decisions) if cap > 0 else 0
    if cap > 0 and remaining <= 0:
        return None, True

    if args.synthetic_bench:
        if max_steps > 0 and step_idx_0 >= max_steps:
            return None, False
        slot_batch = synth_dev_slots[step_idx_0 & 1]
        aw_h = np.asarray(jax.device_get(slot_batch.actor_weight_f32), dtype=np.float32)
        cm_h = (
            np.asarray(jax.device_get(slot_batch.critic_mask_f32), dtype=np.float32)
            if slot_batch.critic_mask_f32 is not None
            else None
        )
        aw_m, cm_m, kept_active, hit_cap = mask_excess_active_rows(aw_h, cm_h, remaining)
        if aw_m is not aw_h:
            slot_batch = slot_batch._replace(
                actor_weight_f32=jax.device_put(aw_m, device),
                critic_mask_f32=jax.device_put(cm_m, device) if cm_m is not None else None,
            )
        return (
            _PrefetchedActorBatch(
                batch=slot_batch,
                slot_id=-1,
                valid_count=kept_active,
                dropped_forced=0,
                mismatches=0,
                rust_ms=0.0,
                encode_ms=0.0,
                h2d_ms=0.0,
                host_wait_ms=0.0,
                ev_trunc_count=synth_ev_trunc_counts[step_idx_0 & 1],
                cand_overflow_count=0,
            ),
            hit_cap,
        )

    assert pf is not None
    t_wait0 = time.perf_counter()
    h_batch = pf.pop_batch()
    host_wait_ms = (time.perf_counter() - t_wait0) * 1.0e3
    if h_batch is None:
        return None, False

    ev_lens_h = h_batch.get("event_lens_i32")
    if cap > 0:
        aw_raw = h_batch["actor_weight_f32"]
        cm_raw = h_batch.get("critic_mask_f32")
        aw_m, cm_m, kept_active, hit_cap = mask_excess_active_rows(aw_raw, cm_raw, remaining)
        if aw_m is not aw_raw:
            h_transfer = {**h_batch, "actor_weight_f32": aw_m}
            if cm_m is not None:
                h_transfer["critic_mask_f32"] = cm_m
        else:
            h_transfer = h_batch
        active_rows = np.flatnonzero(np.asarray(aw_m) > 0.0)
        ev_trunc_count = (
            int(np.count_nonzero(np.asarray(ev_lens_h)[active_rows] >= bc_cfg.max_events))
            if (ev_lens_h is not None and active_rows.size > 0)
            else 0
        )
    else:
        h_transfer = h_batch
        kept_active = int(h_batch["valid_count"])
        hit_cap = False
        ev_trunc_count = (
            int(np.count_nonzero(np.asarray(ev_lens_h)[:kept_active] >= bc_cfg.max_events))
            if (ev_lens_h is not None and kept_active > 0)
            else 0
        )
    t_h2d0 = time.perf_counter()
    d_batch = host_dict_to_device_batch(h_transfer, device, actor_cfg, actor_bc_cfg, for_eval=False)
    h2d_ms = (time.perf_counter() - t_h2d0) * 1.0e3
    return (
        _PrefetchedActorBatch(
            batch=d_batch,
            slot_id=int(h_batch["slot_id"]),
            valid_count=kept_active,
            dropped_forced=int(h_batch.get("dropped_forced", 0)),
            mismatches=int(h_batch.get("mismatches", 0)),
            rust_ms=float(h_batch.get("rust_ms", 0.0)),
            encode_ms=float(h_batch.get("encode_ms", 0.0)),
            h2d_ms=h2d_ms,
            host_wait_ms=host_wait_ms,
            ev_trunc_count=ev_trunc_count,
            cand_overflow_count=int(h_batch.get("cand_overflow_count", 0)),
        ),
        hit_cap,
    )


def resolve_budget_schedule_steps(
    args: argparse.Namespace,
    *,
    global_batch: int,
    max_steps: int,
    sched_total_steps: int,
) -> tuple[int, int]:
    """Resolve effective `(sched_total_steps, swa_target_steps)` under `--max-active-decisions`."""
    max_act = int(args.max_active_decisions)
    eff_sched = int(sched_total_steps)
    if max_act > 0 and int(args.sched_total_steps) <= 0:
        cap_steps = max(1, (max_act + max(1, int(global_batch)) - 1) // max(1, int(global_batch)))
        if args.synthetic_bench and int(args.max_steps) <= 0:
            eff_sched = cap_steps
        else:
            eff_sched = min(eff_sched, cap_steps)
    swa_target = (
        min(eff_sched, int(max_steps))
        if (int(max_steps) > 0 and max_act > 0)
        else (int(max_steps) if int(max_steps) > 0 else eff_sched)
    )
    return eff_sched, swa_target


def compute_swa_target_steps(
    target_steps: int,
    num_snapshots: int,
    tail_frac: float = 0.04,
) -> list[int]:
    """Compute `K` equally spaced target steps across `[max(1, round((1 - tail_frac) * T)), T]`."""
    k = int(num_snapshots)
    t_end = int(target_steps)
    if k <= 0 or t_end <= 0:
        return []
    tf = float(tail_frac)
    if (not math.isfinite(tf)) or not (0.0 < tf <= 1.0):
        raise ValueError(f"swa_tail_frac must be in (0, 1], got {tail_frac}")
    if k == 1:
        return [t_end]
    t_start = max(1, min(t_end, round((1.0 - tf) * float(t_end))))
    raw = [
        max(1, min(t_end, round(t_start + i * (t_end - t_start) / float(k - 1)))) for i in range(k)
    ]
    return sorted(set(raw))


def average_swa_safetensors(
    snapshot_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    actor_cfg: V72ModelConfig | None = None,
    compute_canary: bool = True,
) -> dict[str, str]:
    """Average F32 safetensors SWA snapshots in exact FP64 equal-weight mean and save atomically."""
    plist = [Path(p) for p in snapshot_paths]
    if not plist:
        raise ValueError("Need at least 1 SWA snapshot to average")
    for p in plist:
        if not p.is_file():
            raise FileNotFoundError(f"SWA snapshot not found: {p}")

    acc: dict[str, np.ndarray] = {}
    ref_keys: set[str] | None = None
    ref_compat: dict[str, str] | None = None
    last_meta: dict[str, str] = {}
    for p in plist:
        with st_safe_open(str(p), framework="numpy") as f:
            meta = dict(f.metadata() or {})
            cur_compat = _norm_swa_compat_meta(meta)
            keys = list(f.keys())
            if ref_keys is None:
                ref_keys = set(keys)
                ref_compat = cur_compat
                for k in keys:
                    arr = np.asarray(f.get_tensor(k), dtype=np.float64)
                    if not bool(np.all(np.isfinite(arr))):
                        raise ValueError(f"Non-finite values in SWA snapshot {p} tensor {k!r}")
                    acc[k] = arr
            else:
                if set(keys) != ref_keys:
                    raise ValueError(f"SWA tensor key mismatch in {p}")
                assert ref_compat is not None
                for mk in _SWA_COMPAT_META_KEYS:
                    if cur_compat[mk] != ref_compat[mk]:
                        raise ValueError(
                            f"SWA metadata mismatch for {mk!r} in {p}: "
                            f"{cur_compat[mk]!r} vs {ref_compat[mk]!r} ({plist[0]})"
                        )
                for k in keys:
                    arr = np.asarray(f.get_tensor(k), dtype=np.float64)
                    if arr.shape != acc[k].shape:
                        raise ValueError(
                            f"SWA shape mismatch for {k!r} in {p}: {arr.shape} vs {acc[k].shape}"
                        )
                    if not bool(np.all(np.isfinite(arr))):
                        raise ValueError(f"Non-finite values in SWA snapshot {p} tensor {k!r}")
                    acc[k] += arr
            last_meta = meta

    n_snaps = float(len(plist))
    merged_f32: dict[str, np.ndarray] = {
        k: np.ascontiguousarray(v / n_snaps, dtype=np.float32) for k, v in acc.items()
    }
    meta_out = {k: v for k, v in last_meta.items() if k != "canary_logit_hash"}
    meta_out["is_ema"] = "false"
    meta_out["ema_kind"] = "swa"
    meta_out["swa_num_snapshots"] = str(len(plist))
    meta_out["swa_sources_json"] = json.dumps([p.name for p in plist], separators=(",", ":"))
    if actor_cfg is not None and compute_canary:
        meta_out["canary_logit_hash"] = compute_canary_logit_hash(merged_f32, actor_cfg)
    cfg_for_save = (
        actor_cfg
        if (actor_cfg is not None and meta_out.get("max_events") == str(int(actor_cfg.max_events)))
        else None
    )
    save_safetensors_numpy(
        output_path,
        merged_f32,
        metadata=meta_out,
        privq_factorization_a=None,
        cfg=cfg_for_save,
    )
    return meta_out


class SwaTracker:
    """Tracks tail-window SWA target steps, saves raw snapshots, and writes `actor.swa.safetensors`."""

    def __init__(
        self,
        out_dir: Path,
        *,
        target_steps: int,
        num_snapshots: int,
        tail_frac: float = 0.04,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.num_snapshots = max(0, int(num_snapshots))
        self.enabled = self.num_snapshots > 0
        self.target_steps_list = compute_swa_target_steps(target_steps, num_snapshots, tail_frac)
        self._next_idx = 0
        self.saved_paths: list[Path] = []
        self.saved_steps: set[int] = set()

    def should_capture(self, step: int) -> bool:
        if not self.enabled:
            return False
        s = int(step)
        while (
            self._next_idx < len(self.target_steps_list)
            and self.target_steps_list[self._next_idx] < s
        ):
            self._next_idx += 1
        return (
            self._next_idx < len(self.target_steps_list)
            and s == self.target_steps_list[self._next_idx]
            and s not in self.saved_steps
        )

    def capture(
        self,
        actor_params: ParamsDict,
        actor_cfg: V72ModelConfig,
        bc_cfg: BcTrainConfig,
        *,
        git_sha: str,
        step: int,
        total_decisions: int,
    ) -> Path:
        s = int(step)
        path = save_swa_snapshot_checkpoint(
            self.out_dir,
            snapshot_idx=len(self.saved_paths),
            actor_params=actor_params,
            actor_cfg=actor_cfg,
            bc_cfg=bc_cfg,
            git_sha=git_sha,
            step=s,
            total_decisions=total_decisions,
        )
        self.saved_paths.append(path)
        self.saved_steps.add(s)
        return path

    def finalize(
        self,
        actor_params: ParamsDict,
        actor_cfg: V72ModelConfig,
        bc_cfg: BcTrainConfig,
        *,
        git_sha: str,
        step: int,
        total_decisions: int,
    ) -> Path | None:
        if (not self.enabled) or int(step) <= 0:
            return None
        if len(self.saved_paths) < self.num_snapshots and int(step) not in self.saved_steps:
            self.capture(
                actor_params,
                actor_cfg,
                bc_cfg,
                git_sha=git_sha,
                step=step,
                total_decisions=total_decisions,
            )
        out_path = self.out_dir / "actor.swa.safetensors"
        average_swa_safetensors(
            self.saved_paths, out_path, actor_cfg=actor_cfg, compute_canary=True
        )
        print(
            f"[bc-tpu SWA] averaged {len(self.saved_paths)} snapshots -> {out_path.name}",
            flush=True,
        )
        return out_path
