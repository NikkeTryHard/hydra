from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig, payoff_vector
from hydra3_tpu.eval_tpu import (
    _get_dual_greedy_step_full_fn,
    _get_dual_greedy_step_part_fn,
    compact_partition_sizes,
    evaluate_h2h_tpu,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import _f32, forward_model
from hydra3_tpu.optim import init_opt_state, optimizer_step
from hydra3_tpu.rl_loss import (
    actor_minibatch_loss,
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import CriticReplayGroup
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    StepOutcome,
    make_initial_train_state,
)
from jax import export, lax
from jax._src import mesh as jax_mesh

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")

__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "BootRawPacket",
    "CriticReplayGroup",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "PartitionedLeagueStep",
    "Path",
    "StepOutcome",
    "V72ModelConfig",
    "V72RlConfig",
    "_f32",
    "_get_dual_greedy_step_full_fn",
    "_get_dual_greedy_step_part_fn",
    "actor_minibatch_loss",
    "compact_partition_sizes",
    "evaluate_h2h_tpu",
    "export",
    "forward_model",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_initial_train_state",
    "make_kernel_ops",
    "mext",
    "np",
    "optimizer_step",
    "os",
    "payoff_vector",
    "privq_fork_pair_loss",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "sys",
]
