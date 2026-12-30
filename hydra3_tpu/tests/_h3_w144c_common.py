from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import _mahcu_tpu_ext as mext
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import (
    TerminalVerifiedRing,
    _FastSerialWorker,
    crit_slab_out_shardings,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _flat_raw_k_split_bounds,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _make_lean_raw1_slices,
    make_initial_train_state,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_EXT_DIR = _REPO_ROOT / "build" / "hydra3-tpu"

_ASSETS_DIR = str(_REPO_ROOT / "mahcu" / "assets")

__all__ = [
    "_ASSETS_DIR",
    "_REPO_ROOT",
    "_TPU_EXT_DIR",
    "Any",
    "Hydra3TpuTrainer",
    "Iterator",
    "Path",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_FastSerialWorker",
    "_flat_raw_k_split_bounds",
    "_flat_slice_span",
    "_flat_slice_start",
    "_flat_total_words",
    "_make_lean_raw1_slices",
    "contextlib",
    "crit_slab_out_shardings",
    "init_model_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "mext",
    "np",
    "os",
    "sys",
    "tempfile",
    "time",
    "unpack_tok_pub_packed_jax",
]
