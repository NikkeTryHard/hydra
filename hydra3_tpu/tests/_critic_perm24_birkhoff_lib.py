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
    PRIV_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.model import forward_model, value_head_forward, value_head_forward_sb
from hydra3_tpu.optim import init_opt_state, optimizer_step, param_allows_wd
from hydra3_tpu.rl_loss import (
    PERM24_LOSS_SCALE,
    critic_perm24_ce_loss,
    privq_minibatch_loss,
    privq_tv_loss,
    rank4_soft_ce_loss,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)
from hydra3_tpu.trainer import boot_val_infer_params_to_dict, pack_boot_val_infer_params
from hydra3_tpu.vgrp_h3grp2 import (
    _PERM24_MAT_4X4_NP,
    K_PERMS_24,
    perm4_to_index,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
)
from safetensors import safe_open as st_safe_open

__all__ = [
    "K_PERMS_24",
    "PERM24_LOSS_SCALE",
    "PRIV_WIRE_WIDTH",
    "SEQ_LEN",
    "_PERM24_MAT_4X4_NP",
    "Any",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "boot_val_infer_params_to_dict",
    "compute_canary_logit_hash",
    "count_params",
    "critic_perm24_ce_loss",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "math",
    "muon_slice_map",
    "np",
    "optimizer_step",
    "os",
    "pack_boot_val_infer_params",
    "param_allows_wd",
    "payoff_vector",
    "perm4_to_index",
    "perms24_to_marginals4x4",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "rank4_soft_ce_loss",
    "ranks4_to_perm_index",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tempfile",
    "value_head_forward",
    "value_head_forward_sb",
]
