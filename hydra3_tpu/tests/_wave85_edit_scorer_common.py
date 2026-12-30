from __future__ import annotations

import contextlib
import io
import os
import re
import time
from collections import Counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels import edit_scorer_vmem as esv
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.edit_scorer_vmem import (
    _choose_sb_per_tile_all_k,
    _edit_scorer_all_k_bwd_pallas,
    _edit_scorer_all_k_fwd_pallas,
    _edit_scorer_chosen_bwd_pallas,
    _edit_scorer_chosen_fwd_pallas,
    edit_scorer_all_k_vmem,
    edit_scorer_chosen_vmem,
)
from hydra3_tpu.model import (
    _bf16,
    _decode_edit_desc,
    _f32,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import export, lax
from jax._src import mesh as jax_mesh


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


def _make_scorer_params(
    is_priv: bool, seed: int
) -> tuple[V72ModelConfig, dict[str, jax.Array], list[str]]:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=is_priv)
    params = init_model_params(cfg, seed=seed)
    sc_keys = [k for k in params if k.startswith("scorer.")]
    rng = np.random.default_rng(seed + 91)
    sc_params: dict[str, jax.Array] = {}
    for k in sc_keys:
        v = params[k]
        if float(jnp.linalg.norm(_f32(v))) == 0.0:
            v = jnp.asarray(rng.normal(0.0, 0.1, v.shape).astype(np.float32))
        sc_params[k] = v
    return cfg, sc_params, sc_keys


def _make_rich_edit_batch(
    rng: np.random.Generator,
    B: int,
    lcs_arr: np.ndarray,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate compact `desc_i8` + dense `desc_bk` batches with full Riichi Mahjong edge cases."""
    offs = np.zeros(B, dtype=np.int32)
    running = 0
    for b in range(B):
        offs[b] = running
        running += int(lcs_arr[b])
    TC = max(running + 17, 64)
    desc = np.full((TC, 16), -1, dtype=np.int8)
    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    gid = np.full((TC,), B + 5, dtype=np.int32)

    for b in range(B):
        lc = int(lcs_arr[b])
        for k in range(lc):
            idx = offs[b] + k
            gid[idx] = b
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            row[1] = np.int8(rng.integers(0, 13))
            row[2] = np.int8(rng.integers(-1, 4))
            row[3] = np.int8(rng.integers(-1, 34))
            row[4:7] = rng.integers(0, 2, size=3, dtype=np.int8)
            n_rem = int(rng.integers(0, 5))
            for r in range(n_rem):
                row[7 + r] = np.int8(rng.integers(0, 34)) if r < 2 else row[7]
                row[11 + r] = np.int8(rng.integers(0, 2))
            row[15] = np.int8(rng.integers(0, 2))
            desc[idx] = row
            desc_bk[b, k] = row

    rich_games = np.flatnonzero(lcs_arr >= 8)
    if rich_games.size > 0:
        edge_rows = [
            # Pon (ed0 == ed1 == 5), red ONLY in slot 1
            [0, 5, 2, 5, 1, 0, 1, 5, 5, -1, -1, 0, 1, 0, 0, 1],
            # Ankan (4 equal == 13), red ONLY in slot 3
            [1, 7, -1, 13, 0, 1, 0, 13, 13, 13, 13, 0, 0, 0, 1, 0],
            # Chi (2 distinct tiles 4 and 6, BOTH red -> cnt[0]=2, red_sum=2)
            [2, 4, 3, 5, 1, 1, 1, 4, 6, -1, -1, 1, 1, 0, 0, 1],
            # Pass (null pri, null seat, 0 removals)
            [3, 0, -1, -1, 1, 0, 0, -1, -1, -1, -1, 1, 1, 1, 1, 0],
            # Synthetic 3-distinct removals [4, 4, 6, 7] -> cnt[0]=2, cnt[1]=1
            [4, 8, 1, 22, 0, 0, 1, 4, 4, 6, 7, 0, 1, 1, 0, 1],
            # Out-of-range negative kind (-3 -> 0) & invalid pri=34, src=4
            [5, -3, 4, 34, 1, 1, 1, 33, -1, -1, -1, 0, 0, 0, 0, 1],
            # High kind (25 -> 12) & tile 0 / tile 33 boundary
            [6, 25, 0, 0, 0, 1, 0, 0, 33, -1, -1, 0, 0, 0, 0, 0],
            # All-negative sentinel stress (-1 / -128)
            [7, -1, -128, -1, -1, -1, -1, -1, -128, -1, -1, -1, -1, -1, -1, -1],
        ]
        # Inject into first rich game AND a second rich game in upper half (e.g. s >= 4 when B >= 56!)
        targets = [int(rich_games[0])]
        hi_games = [int(g) for g in rich_games if g >= 28]
        if hi_games:
            targets.append(hi_games[0])
        for bg in targets:
            for k, rvals in enumerate(edge_rows):
                arr = np.asarray(rvals, dtype=np.int8)
                desc[offs[bg] + k] = arr
                desc_bk[bg, k] = arr

    return (
        jnp.asarray(desc),
        jnp.asarray(gid),
        jnp.asarray(offs),
        jnp.asarray(lcs_arr, dtype=jnp.int32),
        jnp.asarray(desc_bk),
    )


__all__ = [
    "Counter",
    "V72ModelConfig",
    "_bf16",
    "_choose_sb_per_tile_all_k",
    "_decode_edit_desc",
    "_edit_scorer_all_k_bwd_pallas",
    "_edit_scorer_all_k_fwd_pallas",
    "_edit_scorer_chosen_bwd_pallas",
    "_edit_scorer_chosen_fwd_pallas",
    "_f32",
    "_make_rich_edit_batch",
    "_make_scorer_params",
    "_max_abs",
    "_rel",
    "contextlib",
    "edit_scorer_all_k_vmem",
    "edit_scorer_chosen_forward",
    "edit_scorer_chosen_vmem",
    "edit_scorer_forward",
    "esv",
    "export",
    "init_model_params",
    "io",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "np",
    "os",
    "pl",
    "re",
    "time",
]
