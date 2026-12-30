from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    payoff_vector,
)
from hydra3_tpu.kernels.edit_scorer_vmem import (
    edit_scorer_all_k_qboost4_vmem,
    edit_scorer_all_k_vmem,
    make_edit_scorer_vmem_ops,
)
from hydra3_tpu.model import (
    ParamsDict,
    _bf16,
    _f32,
    edit_scorer_forward,
    forward_model,
    reprice_q4_rel_from_rank4,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import lax

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

__all__ = [
    "CAND_FEAT_COLS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "ParamsDict",
    "Path",
    "V72ModelConfig",
    "_bf16",
    "_f32",
    "edit_scorer_all_k_qboost4_vmem",
    "edit_scorer_all_k_vmem",
    "edit_scorer_forward",
    "forward_model",
    "init_model_params",
    "jax",
    "jnp",
    "lax",
    "make_edit_scorer_vmem_ops",
    "np",
    "os",
    "payoff_vector",
    "reprice_q4_rel_from_rank4",
    "sys",
    "time",
]
