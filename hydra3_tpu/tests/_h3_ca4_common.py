from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.model import (
    assignment4x4_perm24_and_marginals,
    forward_model,
    value_head_forward,
    value_head_forward_sb,
)
from hydra3_tpu.rl_loss import (
    critic_assign4x4_ce_loss,
    privq_minibatch_loss,
    privq_tv_loss,
    rank4_soft_ce_loss,
)
from hydra3_tpu.safetensors_io import (
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    save_safetensors_params,
)
from safetensors import safe_open as st_safe_open

from hydra3_v8.pl120_decomp import (
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    S4_PERM_MATRICES,
    assignment_cross_entropy_and_grad,
    assignment_perm24_probs,
    assignment_rank_marginals,
    project_assignment_gauge,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

_TRAIN_MOD_CACHE: Any = None

_CALIB_MOD_CACHE: Any = None

__all__ = [
    "HYDRA_ARENA_CONSTANT_SUM",
    "HYDRA_ARENA_UTILITY",
    "PRIV_EXTRA_COLS",
    "PRIV_WIRE_WIDTH",
    "PUBLIC_WIRE_WIDTH",
    "S4_PERM_MATRICES",
    "SEQ_LEN",
    "_CALIB_MOD_CACHE",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_TRAIN_MOD_CACHE",
    "Any",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "assignment4x4_perm24_and_marginals",
    "assignment_cross_entropy_and_grad",
    "assignment_perm24_probs",
    "assignment_rank_marginals",
    "count_params",
    "critic_assign4x4_ce_loss",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "jax",
    "jnp",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "math",
    "np",
    "os",
    "payoff_vector",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "project_assignment_gauge",
    "rank4_soft_ce_loss",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tempfile",
    "value_head_forward",
    "value_head_forward_sb",
]
