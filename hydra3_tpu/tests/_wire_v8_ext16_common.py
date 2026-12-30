from __future__ import annotations

# ruff: noqa: E402
import importlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MAX_EVENTS_V8,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V8,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import _flat_slice_max_events
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict, _compute_stem_r0, forward_model
from hydra3_tpu.opd_buffer import opd_shard_specs
from hydra3_tpu.s3_symmetry import (
    S3_NUM_PERMS,
    S3_TILE37_GATHER,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_tok_ext,
    permute_tok_pub,
    sanitize_tok_pub_s3,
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
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing
from hydra3_tpu.trainer import _flat_raw_k_split_bounds, _flat_raw_k_v73_bf16_bounds
from jax import export, lax
from jax._src import mesh as jax_mesh
from safetensors import safe_open as st_safe_open


def _import_mext() -> Any:
    return importlib.import_module("_mahcu_tpu_ext")


def _max_abs(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _collect_live_v6_v8_views(
    *,
    batch: int = 8,
    seed: int = 20260808,
    max_ticks: int = 48,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Step matched v6 and v8 C++ pools identically until v8 `tok_ext_u16` has non-zero features."""
    mext = _import_mext()
    assert int(mext.WIRE_VERSION_V8) == WIRE_VERSION_V8
    assert int(mext.MAX_EVENTS_V8) == MAX_EVENTS_V8
    assert int(mext.TOK_EXT_COLS_V8) == TOK_EXT_COLS_V8

    pool_v6 = mext.MahCuTpuPool(
        _TABLES_DIR, batch, 1, 2, seed, 0, 16, wire_version=WIRE_VERSION_V72
    )
    pool_v8 = mext.MahCuTpuPool(_TABLES_DIR, batch, 1, 2, seed, 0, 16, wire_version=WIRE_VERSION_V8)
    pool_v6.reset_cohort(0, True)
    pool_v8.reset_cohort(0, True)

    rng = np.random.default_rng(seed + 17)
    v6_sel: dict[str, Any] | None = None
    v8_sel: dict[str, Any] | None = None
    for _ in range(max_ticks):
        v6 = pool_v6.views(0)
        v8 = pool_v8.views(0)
        ext_nz = int(np.count_nonzero(v8["tok_ext_u16"]))
        has_choice = bool(np.any(np.asarray(v8["legal_counts"], dtype=np.int32) >= 2))
        if ext_nz > 0 and has_choice:
            v6_sel = {k: np.array(val, copy=True) for k, val in v6.items() if hasattr(val, "shape")}
            v8_sel = {k: np.array(val, copy=True) for k, val in v8.items() if hasattr(val, "shape")}
            break
        lcs = np.maximum(np.asarray(v6["legal_counts"], dtype=np.int32), 1)
        aids_bk = np.asarray(v6["cand_action_id_bk"], dtype=np.int32)
        pick_k = rng.integers(0, lcs, dtype=np.int32)
        acts = aids_bk[np.arange(batch, dtype=np.int32), pick_k].astype(np.int32)
        pool_v6.step_and_encode(0, acts, False, False)
        pool_v8.step_and_encode(0, acts, False, False)

    assert v6_sel is not None and v8_sel is not None, (
        "Failed to encounter non-zero wire_version=8 tok_ext_u16 within max_ticks"
    )
    return v6_sel, v8_sel


__all__ = [
    "MAX_EVENTS_V8",
    "MAX_EVENTS_V72",
    "MAX_EVENTS_V73",
    "PUBLIC_WIRE_WIDTH",
    "S3_NUM_PERMS",
    "S3_TILE37_GATHER",
    "SEQ_LEN",
    "TOK_EXT_COLS_V8",
    "WIRE_VERSION_V8",
    "WIRE_VERSION_V72",
    "WIRE_VERSION_V73",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "ParamsDict",
    "Path",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_collect_live_v6_v8_views",
    "_compute_stem_r0",
    "_ext_dir",
    "_flat_raw_k_split_bounds",
    "_flat_raw_k_v73_bf16_bounds",
    "_flat_slice_max_events",
    "_import_mext",
    "_max_abs",
    "compute_canary_logit_hash",
    "count_params",
    "expected_param_specs",
    "export",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_kernel_ops",
    "muon_slice_map",
    "np",
    "opd_shard_specs",
    "os",
    "permute_b1_cd1",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_tok_ext",
    "permute_tok_pub",
    "sanitize_tok_pub_s3",
    "save_safetensors_params",
    "st_safe_open",
    "supports_vertical_vmem_backbone",
    "sys",
    "tempfile",
]
