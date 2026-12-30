"""Hydra3 v7.2/v7.3/v7.4 Human Behavioral Cloning (BC) Trainer on TPU v6e-1.

Thin CLI entrypoint delegating to the `hydra3_tpu.cli.train_bc` package while
preserving pre-JAX runtime environment setup and `--help`/argparse behavior.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_BUILD_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
if _TPU_BUILD_DIR.is_dir() and str(_TPU_BUILD_DIR) not in sys.path:
    sys.path.append(str(_TPU_BUILD_DIR))

from hydra3_tpu.runtime_env import (
    configure_tpu_runtime_env,
    configure_xla_cache_env,
)

_scoped_vmem_kib = configure_tpu_runtime_env()
configure_xla_cache_env(default_cache_dir=_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1")

from hydra3_tpu.cli.train_bc import (
    K_MAX,
    PQ_METRIC_KEYS,
    BcBatch,
    BcGlobalDenoms,
    BcPrivqDeviceBatch,
    BcPrivqTrainState,
    BcRuntimeComponents,
    BcTrainConfig,
    BcTrainState,
    _append_jsonl,
    _as_bf16_opt,
    _as_bf16_u16,
    _atomic_write_text,
    _bce_elem_with_logits,
    _can_hoist_bb,
    _decode_b1_target_4x37,
    _decode_b2_target_3x34,
    _ema_beta_bias_corrected,
    _huber_loss,
    _parse_profile_steps,
    _PrefetchedActorBatch,
    _reshape_batch_ga,
    _resolve_bc_worker_counts,
    _resolve_git_sha,
    _row_masks_from_batch,
    _split_dir_args,
    _stack_bb,
    _unstack_bb,
    _update_ema_safe,
    accumulate_bc_grads_scan,
    actor_bc_microbatch_loss,
    build_bc_ckpt_metadata,
    build_model_configs,
    build_rl_opt_config,
    build_run_configs_from_args,
    build_synthetic_device_slots,
    compute_global_denoms,
    compute_privq_denoms,
    create_bc_train_prefetcher,
    create_train_prefetcher,
    emit_log_record,
    estimate_sched_total_steps,
    fetch_next_device_batch,
    host_dict_to_device_batch,
    host_privq_dict_to_device_batch,
    init_bc_privq_state,
    init_bc_runtime_components,
    init_bc_train_state,
    main,
    make_bc_eval_step_fn,
    make_bc_privq_step_fn,
    make_bc_train_step_fn,
    make_synthetic_batch_np,
    materialize_metrics,
    parse_args,
    privq_bc_microbatch_loss,
    run_validation,
    save_bc_checkpoint,
    save_best_bc_checkpoints,
    save_final_bc_checkpoints,
    save_periodic_bc_checkpoints,
    select_privq_val_metric,
    wsd_lr_bc,
)

__all__ = [
    "K_MAX",
    "PQ_METRIC_KEYS",
    "BcBatch",
    "BcGlobalDenoms",
    "BcPrivqDeviceBatch",
    "BcPrivqTrainState",
    "BcRuntimeComponents",
    "BcTrainConfig",
    "BcTrainState",
    "_PrefetchedActorBatch",
    "_append_jsonl",
    "_as_bf16_opt",
    "_as_bf16_u16",
    "_atomic_write_text",
    "_bce_elem_with_logits",
    "_can_hoist_bb",
    "_decode_b1_target_4x37",
    "_decode_b2_target_3x34",
    "_ema_beta_bias_corrected",
    "_huber_loss",
    "_parse_profile_steps",
    "_reshape_batch_ga",
    "_resolve_bc_worker_counts",
    "_resolve_git_sha",
    "_row_masks_from_batch",
    "_split_dir_args",
    "_stack_bb",
    "_unstack_bb",
    "_update_ema_safe",
    "accumulate_bc_grads_scan",
    "actor_bc_microbatch_loss",
    "build_bc_ckpt_metadata",
    "build_model_configs",
    "build_rl_opt_config",
    "build_run_configs_from_args",
    "build_synthetic_device_slots",
    "compute_global_denoms",
    "compute_privq_denoms",
    "create_bc_train_prefetcher",
    "create_train_prefetcher",
    "emit_log_record",
    "estimate_sched_total_steps",
    "fetch_next_device_batch",
    "host_dict_to_device_batch",
    "host_privq_dict_to_device_batch",
    "init_bc_privq_state",
    "init_bc_runtime_components",
    "init_bc_train_state",
    "main",
    "make_bc_eval_step_fn",
    "make_bc_privq_step_fn",
    "make_bc_train_step_fn",
    "make_synthetic_batch_np",
    "materialize_metrics",
    "parse_args",
    "privq_bc_microbatch_loss",
    "run_validation",
    "save_bc_checkpoint",
    "save_best_bc_checkpoints",
    "save_final_bc_checkpoints",
    "save_periodic_bc_checkpoints",
    "select_privq_val_metric",
    "wsd_lr_bc",
]

if __name__ == "__main__":
    raise SystemExit(main())
