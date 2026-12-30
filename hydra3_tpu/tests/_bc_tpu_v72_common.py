"""Fast CPU unit tests for the Hydra3 v7.2/v7.3/v7.4 TPU Human BC trainer."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu"))
if str(REPO / "hydra3_tpu" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu" / "scripts"))

import train_bc_tpu_v72 as bc_mod  # type: ignore[import-not-found]
import train_tpu_v72 as rl_mod  # type: ignore[import-not-found]
from hydra3_tpu.config import infer_model_cfg_from_ckpt, payoff_vector
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import (
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)


def _assert_all_finite_tree(tree: object, label: str) -> None:
    leaves = jax.tree.leaves(tree)
    for idx, leaf in enumerate(leaves):
        arr = np.asarray(jax.device_get(leaf))
        assert bool(np.all(np.isfinite(arr))), f"{label}: non-finite values in leaf {idx}"


def _tree_max_abs_diff(a: dict[str, jax.Array], b: dict[str, jax.Array]) -> tuple[str, float]:
    assert set(a) == set(b), f"Key mismatch: {set(a) ^ set(b)}"
    worst_k = ""
    worst_d = 0.0
    for k in sorted(a):
        da = np.asarray(jax.device_get(a[k]), dtype=np.float32)
        db = np.asarray(jax.device_get(b[k]), dtype=np.float32)
        d = float(np.max(np.abs(da - db))) if da.size > 0 else 0.0
        if d > worst_d:
            worst_d = d
            worst_k = k
    return worst_k, worst_d


__all__ = [
    "REPO",
    "Path",
    "_assert_all_finite_tree",
    "_tree_max_abs_diff",
    "annotations",
    "argparse",
    "bc_mod",
    "dataclasses",
    "forward_model",
    "infer_model_cfg_from_ckpt",
    "jax",
    "jnp",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "np",
    "os",
    "params_to_numpy_f32",
    "payoff_vector",
    "rl_mod",
    "save_safetensors_numpy",
    "st_safe_open",
    "sys",
    "tempfile",
]
