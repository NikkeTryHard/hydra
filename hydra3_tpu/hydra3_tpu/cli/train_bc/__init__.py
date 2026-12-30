"""Hydra3 v7.2/v7.3/v7.4 Human Behavioral Cloning trainer package."""

from __future__ import annotations

from hydra3_tpu.cli.train_bc.args import _parse_profile_steps, _split_dir_args, parse_args
from hydra3_tpu.cli.train_bc.checkpoint import (
    build_bc_ckpt_metadata,
    save_bc_checkpoint,
    save_best_bc_checkpoints,
    save_final_bc_checkpoints,
    save_periodic_bc_checkpoints,
)
from hydra3_tpu.cli.train_bc.config import (
    build_model_configs,
    build_rl_opt_config,
    build_run_configs_from_args,
    estimate_sched_total_steps,
    wsd_lr_bc,
)
from hydra3_tpu.cli.train_bc.eval_loop import run_validation
from hydra3_tpu.cli.train_bc.io_utils import (
    _append_jsonl,
    _atomic_write_text,
    _resolve_git_sha,
)
from hydra3_tpu.cli.train_bc.loader import (
    build_synthetic_device_slots,
    create_bc_train_prefetcher,
    create_train_prefetcher,
    fetch_next_device_batch,
    host_dict_to_device_batch,
    host_privq_dict_to_device_batch,
    make_synthetic_batch_np,
    select_privq_val_metric,
)
from hydra3_tpu.cli.train_bc.log_utils import (
    PQ_METRIC_KEYS,
    emit_log_record,
    materialize_metrics,
)
from hydra3_tpu.cli.train_bc.loss import (
    actor_bc_microbatch_loss,
    privq_bc_microbatch_loss,
)
from hydra3_tpu.cli.train_bc.loss_common import (
    _as_bf16_opt,
    _as_bf16_u16,
    _bce_elem_with_logits,
    _decode_b1_target_4x37,
    _decode_b2_target_3x34,
    _huber_loss,
    _row_masks_from_batch,
    compute_global_denoms,
    compute_privq_denoms,
)
from hydra3_tpu.cli.train_bc.runner import main
from hydra3_tpu.cli.train_bc.scan import (
    _can_hoist_bb,
    _reshape_batch_ga,
    _stack_bb,
    _unstack_bb,
    accumulate_bc_grads_scan,
)
from hydra3_tpu.cli.train_bc.state import (
    _resolve_bc_worker_counts,
    init_bc_privq_state,
    init_bc_runtime_components,
    init_bc_train_state,
)
from hydra3_tpu.cli.train_bc.step import (
    _ema_beta_bias_corrected,
    _update_ema_safe,
    make_bc_eval_step_fn,
    make_bc_privq_step_fn,
    make_bc_train_step_fn,
)
from hydra3_tpu.cli.train_bc.types import (
    K_MAX,
    BcBatch,
    BcGlobalDenoms,
    BcPrivqDeviceBatch,
    BcPrivqTrainState,
    BcRuntimeComponents,
    BcTrainConfig,
    BcTrainState,
    _PrefetchedActorBatch,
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
