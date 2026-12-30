"""Fast pure-CPU unit tests for H3GRP2 V_GRP and Wait-Conditioned 13-Step AR B-Net v7.3.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH=hydra3_tpu \\
        python3 -u hydra3_tpu/tests/test_bnet_vgrp_tpu.py
"""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.bnet_tpu import (
    BLOCK_LENS,
    BLOCK_STARTS,
    BNET_CTX_DIM,
    BNET_NOT_TENPAI,
    FACE37_TO_TOK34,
    BNetV73Config,
    bnet_v73_log_prob,
    bnet_v73_loss,
    bnet_v73_sample_worlds,
    bnet_v73_train_step,
    bnet_v73_wait_log_probs,
    init_bnet_v73_params,
    init_bnet_v73_train_state,
    load_bnet_v73_safetensors,
    sample_wait_targets_from_mask,
    save_bnet_v73_safetensors,
)
from hydra3_tpu.safetensors_io import count_params
from hydra3_tpu.vgrp_h3grp2 import (
    H3GRP2_BIN_BYTES,
    H3GRP2_HEADER_BYTES,
    H3GRP2_MAGIC,
    H3GRP2_PARAM_COUNT,
    K_PERMS_24,
    encode_h3grp2_features,
    h3grp2_predict,
    h3grp2_probs24,
    h3grp2_train_step,
    init_h3grp2_params,
    init_h3grp2_state,
    init_wind_from_dealer,
    load_h3grp2_bin,
    load_h3grp2_safetensors,
    perm4_to_index,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
    reprice_marginals4x4,
    save_h3grp2_bin,
    save_h3grp2_safetensors,
)

_TINY_BNET_CFG = BNetV73Config(
    enc_dim=32,
    d_model=32,
    n_layers=2,
    n_heads=2,
    ffn_dim=64,
    sf_rank=8,
    wait_rank=16,
    wait_emb_dim=16,
    cond_dropout=0.20,
    lambda_wait=0.25,
)


def _load_train_bnet_module():
    script_path = Path(__file__).resolve().parents[1] / "legacy" / "scripts" / "train_bnet_tpu.py"
    spec = importlib.util.spec_from_file_location("train_bnet_tpu_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_train_h3grp2_module():
    script_path = Path(__file__).resolve().parents[1] / "legacy" / "scripts" / "train_h3grp2_v72.py"
    spec = importlib.util.spec_from_file_location("train_h3grp2_v72_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_hidden_batch(
    batch_size: int, seed: int = 123
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic conserved hidden counts `[B, 4, 37]`, `row_sums [B, 4]`, `col_sums [B, 37]`."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((batch_size, 4, 37), dtype=np.int32)
    for b in range(batch_size):
        # Build unseen deck adhering to exact Mahjong caps (4 std, 3 non-red 5s, 1 red 5).
        pool: list[int] = []
        for f in range(37):
            if f >= 34:
                cap = 1
            elif f in (4, 13, 22):
                cap = 3
            else:
                cap = 4
            c = int(rng.integers(0, cap + 1))
            pool.extend([f] * c)
        rng.shuffle(pool)
        # Ensure enough tiles for 3 opponent hands (7..13 tiles each) + wall remainder.
        if len(pool) < 50:
            for f in range(10):
                pool.extend([f] * (4 - pool.count(f)))
        hand_sizes = [int(rng.choice([7, 10, 13])) for _ in range(3)]
        cursor = 0
        for z in range(3):
            for f in pool[cursor : cursor + hand_sizes[z]]:
                counts[b, z, f] += 1
            cursor += hand_sizes[z]
        for f in pool[cursor:]:
            counts[b, 3, f] += 1
    row_sums = counts.sum(axis=2).astype(np.int32)
    col_sums = counts.sum(axis=1).astype(np.int32)
    return counts, row_sums, col_sums


__all__ = [
    "BLOCK_LENS",
    "BLOCK_STARTS",
    "BNET_CTX_DIM",
    "BNET_NOT_TENPAI",
    "FACE37_TO_TOK34",
    "H3GRP2_BIN_BYTES",
    "H3GRP2_HEADER_BYTES",
    "H3GRP2_MAGIC",
    "H3GRP2_PARAM_COUNT",
    "K_PERMS_24",
    "_TINY_BNET_CFG",
    "BNetV73Config",
    "Path",
    "_load_train_bnet_module",
    "_load_train_h3grp2_module",
    "_make_synthetic_hidden_batch",
    "annotations",
    "bnet_v73_log_prob",
    "bnet_v73_loss",
    "bnet_v73_sample_worlds",
    "bnet_v73_train_step",
    "bnet_v73_wait_log_probs",
    "count_params",
    "encode_h3grp2_features",
    "h3grp2_predict",
    "h3grp2_probs24",
    "h3grp2_train_step",
    "importlib",
    "init_bnet_v73_params",
    "init_bnet_v73_train_state",
    "init_h3grp2_params",
    "init_h3grp2_state",
    "init_wind_from_dealer",
    "jax",
    "jnp",
    "load_bnet_v73_safetensors",
    "load_h3grp2_bin",
    "load_h3grp2_safetensors",
    "math",
    "np",
    "perm4_to_index",
    "perms24_to_marginals4x4",
    "ranks4_to_perm_index",
    "reprice_marginals4x4",
    "sample_wait_targets_from_mask",
    "save_bnet_v73_safetensors",
    "save_h3grp2_bin",
    "save_h3grp2_safetensors",
    "struct",
    "sys",
    "tempfile",
]
