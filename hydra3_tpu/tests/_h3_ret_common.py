from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import jax
import jax.export as jax_export
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig, infer_model_cfg_from_ckpt
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.kernels import event_gru_vmem as egv
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.event_gru_vmem import (
    compute_next_info,
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
)
from hydra3_tpu.model import _select_event_gru_fused_40_op, event_gru_forward, forward_model
from hydra3_tpu.optim import init_opt_state, param_allows_wd
from hydra3_tpu.s3_symmetry import (
    S3_NUM_PERMS,
    S3_TOKEN39_GATHER,
    permute_events_u32,
    project_s3_equiv_params,
)
from hydra3_tpu.safetensors_io import (
    count_params,
    expected_param_specs,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    save_opt_state_safetensors,
    save_safetensors_params,
)
from hydra3_tpu.search_opd_tpu import make_stage1_privq_broadcast_fn
from hydra3_tpu.trainer import (
    _rollout_to_eval_infer,
    boot_val_infer_params_to_dict,
    pack_boot_val_infer_params,
    pack_rollout_infer_params,
    rollout_infer_params_to_dict,
)
from jax._src import mesh as jax_mesh
from safetensors import safe_open as st_safe_open

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

_EVENT_GRU_KEYS: tuple[str, ...] = (
    "event_gru.emb_table",
    "event_gru.dw1_w",
    "event_gru.dw1_b",
    "event_gru.dw2_w",
    "event_gru.dw2_b",
    "event_gru.gru_wx",
    "event_gru.gru_wh",
    "event_gru.gru_bx",
    "event_gru.gru_bh",
    "event_gru.w_out_proj",
)

_EVENT_GRU_RES_KEYS: tuple[str, ...] = (
    *_EVENT_GRU_KEYS,
    "event_gru.retro_alpha",
    "event_gru.w_censor",
)

_INFORMATIVE_KINDS = frozenset({1, 3, 4, 5, 6, 7, 8})

__all__ = [
    "S3_NUM_PERMS",
    "S3_TOKEN39_GATHER",
    "SEQ_LEN",
    "_EVENT_GRU_KEYS",
    "_EVENT_GRU_RES_KEYS",
    "_INFORMATIVE_KINDS",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "_rollout_to_eval_infer",
    "_select_event_gru_fused_40_op",
    "boot_val_infer_params_to_dict",
    "compute_next_info",
    "contextlib",
    "count_params",
    "egv",
    "eval_infer_params_to_dict",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "io",
    "jax",
    "jax_export",
    "jax_mesh",
    "jnp",
    "load_opt_state_safetensors",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_event_gru_fused_vmem_op",
    "make_event_gru_vmem_tb_op",
    "make_stage1_privq_broadcast_fn",
    "math",
    "np",
    "os",
    "pack_boot_val_infer_params",
    "pack_eval_infer_params",
    "pack_rollout_infer_params",
    "param_allows_wd",
    "permute_events_u32",
    "pl",
    "project_s3_equiv_params",
    "re",
    "rollout_infer_params_to_dict",
    "save_opt_state_safetensors",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tempfile",
    "time",
]
