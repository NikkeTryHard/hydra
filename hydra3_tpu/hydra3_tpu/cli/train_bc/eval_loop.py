"""Validation loop for the Hydra3 Human BC trainer."""

from __future__ import annotations

from typing import Any

import jax

from hydra3_tpu.cli.train_bc.loader import host_dict_to_device_batch, select_privq_val_metric
from hydra3_tpu.cli.train_bc.types import K_MAX, BcTrainConfig, BcTrainState
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.model import ParamsDict


def run_validation(
    eval_step_fn: Any,
    state: BcTrainState,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    device: jax.Device,
    *,
    privq_ema: ParamsDict | None = None,
    prefetcher_cls: Any,
    tables_dir: str,
    train_dirs: list[str],
    val_dirs: list[str],
    manifest_cache: str,
    rust_workers: int,
    encode_workers: int,
    tenhou_00a9_only: bool,
    val_max_decisions: int,
    seed: int,
) -> dict[str, float] | None:
    """Run held-out validation over `actor_ema` + `privq_ema` with overlapped H2D."""
    if val_max_decisions <= 0:
        return None
    eff_privq_ema = privq_ema if privq_ema is not None else state.privq_ema
    val_pf = prefetcher_cls(
        tables_dir=tables_dir,
        train_dirs=train_dirs,
        val_dirs=val_dirs,
        manifest_cache=manifest_cache,
        batch_size=bc_cfg.global_batch,
        wire_version=bc_cfg.wire_version,
        max_events=bc_cfg.max_events,
        max_cands=K_MAX,
        reservoir_decisions=0,
        chunk_decisions=min(65536, max(bc_cfg.global_batch, val_max_decisions)),
        rust_workers=max(1, int(rust_workers)),
        encode_workers=max(1, int(encode_workers)),
        seed=int(seed),
        tenhou_00a9_only=bool(tenhou_00a9_only),
        privq_factorization_a=bool(bc_cfg.privq_factorization_a),
        critic_subsample_kyoku=False,
        drop_forced=False,
        privq_batch_size=0,
        is_val=True,
        epochs=1,
    )
    acc = {
        "sum_w_ce_hard": 0.0,
        "sum_w_top1": 0.0,
        "sum_w_top3": 0.0,
        "sum_w_ent": 0.0,
        "sum_w_pol": 0.0,
        "sum_w_q_ce": 0.0,
        "sum_w_q_mse": 0.0,
        "sum_w_q": 0.0,
        "sum_w_v_ce": 0.0,
        "sum_w_v_seat": 0.0,
        "sum_w_hlg": 0.0,
        "sum_hlg_w": 0.0,
    }
    decs_seen = 0
    try:
        cur_host = val_pf.pop_batch()
        if cur_host is None:
            return None
        cur_dev = host_dict_to_device_batch(cur_host, device, actor_cfg, bc_cfg, for_eval=True)
        cur_slot = int(cur_host["slot_id"])
        cur_valid = int(cur_host["valid_count"])
        pending_out: dict[str, jax.Array] | None = None

        while True:
            out_m = eval_step_fn(state.actor_ema, eff_privq_ema, cur_dev)
            jax.block_until_ready(cur_dev)
            val_pf.release_slot(cur_slot)
            decs_seen += cur_valid

            if pending_out is not None:
                host_prev = jax.device_get(pending_out)
                for k in acc:
                    acc[k] += float(host_prev[k])
            pending_out = out_m

            if decs_seen >= val_max_decisions:
                break
            nxt_host = val_pf.pop_batch()
            if nxt_host is None:
                break
            cur_dev = host_dict_to_device_batch(nxt_host, device, actor_cfg, bc_cfg, for_eval=True)
            cur_slot = int(nxt_host["slot_id"])
            cur_valid = int(nxt_host["valid_count"])

        if pending_out is not None:
            host_last = jax.device_get(pending_out)
            for k in acc:
                acc[k] += float(host_last[k])
    finally:
        val_pf.close()

    if acc["sum_w_pol"] <= 0.0:
        return None
    val_ce = acc["sum_w_ce_hard"] / acc["sum_w_pol"]
    val_top1 = acc["sum_w_top1"] / acc["sum_w_pol"]
    val_top3 = acc["sum_w_top3"] / acc["sum_w_pol"]
    val_ent = acc["sum_w_ent"] / acc["sum_w_pol"]
    val_q_ce = (acc["sum_w_q_ce"] / acc["sum_w_q"]) if acc["sum_w_q"] > 0.0 else 0.0
    val_q_mse = (acc["sum_w_q_mse"] / acc["sum_w_q"]) if acc["sum_w_q"] > 0.0 else 0.0
    val_v_ce = (acc["sum_w_v_ce"] / acc["sum_w_v_seat"]) if acc["sum_w_v_seat"] > 0.0 else 0.0
    val_v_hlg = (acc["sum_w_hlg"] / acc["sum_hlg_w"]) if acc["sum_hlg_w"] > 0.0 else 0.0
    val_critic_score = (
        select_privq_val_metric(bc_cfg, val_q_ce=val_q_ce, val_v_ce=val_v_ce, val_q_mse=val_q_mse)
        if bc_cfg.train_privq
        else 0.0
    )
    return {
        "val_ce": val_ce,
        "val_top1": val_top1,
        "val_top3": val_top3,
        "val_ent": val_ent,
        "val_q_ce": val_q_ce,
        "val_q_mse": val_q_mse,
        "val_v_ce": val_v_ce,
        "val_v_hlg": val_v_hlg,
        "val_critic_score": val_critic_score,
        "val_decisions": float(decs_seen),
    }
