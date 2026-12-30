"""Exact finite-MDP oracle, sequential sampler, JAX grad parity, and CLI tests for Breakthrough #9."""

# ruff: noqa: E402
from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.paired_pg import (
    PLACEMENT_COMPONENTS,
    U_AVOID4,
    U_FIRST,
    U_TOP2,
    U_TOTAL,
    paired_pg_component_grads,
    paired_pg_surrogate_loss,
    placement_contrast_components,
    placement_utility_components,
    rollout_paired_continuations_tpu,
    sample_distinct_action_pair_np,
    sample_paired_gumbel_actions_dense_bk,
)
from hydra3_tpu.safetensors_io import init_model_params

_PAIRED_PG_DIR = _TPU_PKG_ROOT / "hydra3_tpu" / "paired_pg"
_DIAG_CLI_PATH = _TPU_PKG_ROOT / "legacy" / "scripts" / "diag_paired_pg_tpu.py"


def _load_diag_cli_module() -> Any:
    mod_name = "_diag_paired_pg_tpu_under_test"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, str(_DIAG_CLI_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


__all__ = [
    "PLACEMENT_COMPONENTS",
    "U_AVOID4",
    "U_FIRST",
    "U_TOP2",
    "U_TOTAL",
    "_DIAG_CLI_PATH",
    "_PAIRED_PG_DIR",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "_load_diag_cli_module",
    "_softmax_f64",
    "annotations",
    "ast",
    "importlib",
    "init_model_params",
    "jax",
    "jnp",
    "json",
    "math",
    "np",
    "os",
    "paired_pg_component_grads",
    "paired_pg_surrogate_loss",
    "placement_contrast_components",
    "placement_utility_components",
    "rollout_paired_continuations_tpu",
    "sample_distinct_action_pair_np",
    "sample_paired_gumbel_actions_dense_bk",
    "sys",
]
