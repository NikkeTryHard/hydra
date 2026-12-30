"""Exhaustive pure-CPU unit test suite for Hydra3 v8.0b Mikiri Per-Tile Action Readout.

Covers:
1. Exhaustive 125-action (`0..124` + Ankan `primary_face==-1` + Kakan + red-5 tsumogiri/riichi)
   0-collision bijection for `K=16` and `K=20`.
2. `per_tile_readout_forward` `is_sb=True` vs `is_sb=False` forward + VJP gradient parity
   (`< 1e-5`), softcap, illegal-slot masking, and chosen/compact/direct-index dispatch.
3. Safetensors save/load + `__metadata__` + `infer_model_cfg_from_ckpt` + `EvalInferParams`
   pack/unpack round-trip + `hydra3_v8/_runtime.py` search runtime compatibility.
4. Exact 6-permutation S_3 equivariance of `per_tile` readout (`0.000` head diff) and full
   end-to-end S_3-equivariant `forward_model`.
5. 100% backward compatibility of `readout_mode="edit_scorer"` and `PrivQCritic`.
6. CLI flag parsing, auto-inference, `augment_mode` fallback, and `bootstrap_v8_tpu.py --with-bc`.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(_REPO_ROOT, ".pixi", "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import importlib.util
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

_TPU_PKG_ROOT = os.path.join(_REPO_ROOT, "hydra3_tpu")
if _TPU_PKG_ROOT not in sys.path:
    sys.path.insert(0, _TPU_PKG_ROOT)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PUBLIC_WIRE_WIDTH,
    READOUT_GLOB_SLOTS,
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
    RED5_FACES,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    infer_model_cfg_from_ckpt,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.kernels.attn_s39_packed import pack_games_3_3d, unpack_games_3_3d
from hydra3_tpu.model import (
    desc_bk_to_readout_idx,
    forward_model,
    per_tile_readout_forward,
)
from hydra3_tpu.s3_symmetry import (
    permute_desc_bk,
    permute_events_u32,
    permute_tok_ext,
    permute_tok_pub,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    expected_param_specs,
    init_model_params,
    init_privq_from_actor,
    load_safetensors_metadata,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)
from safetensors import safe_open as st_safe_open

# Canonical MahCu v7.1+ action descriptor kind constants (mahcu/include/mahcu/token_wire.hpp:81-94)
_KIND_PASS = 0
_KIND_DISCARD = 1
_KIND_TSUMOGIRI = 2
_KIND_RIICHI_DISCARD = 3
_KIND_CHI = 4
_KIND_PON = 5
_KIND_DAIMINKAN = 6
_KIND_ANKAN = 7
_KIND_KAKAN = 8
_KIND_RON = 9
_KIND_TSUMO = 10
_KIND_KYUUSHU = 11


def _load_module_from_path(mod_name: str, rel_path: str) -> Any:
    path = Path(_REPO_ROOT) / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None, f"Could not load spec for {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_desc_row(
    aid: int,
    kind: int,
    *,
    primary_face: int,
    primary_red: int = 0,
    source: int = 4,
    from_draw: int = 0,
    declare_riichi: int = 0,
    rem0: int = -1,
    rem1: int = -1,
    rem2: int = -1,
    rem3: int = -1,
    claim_intent: int = 0,
) -> np.ndarray:
    row = np.full((16,), -1, dtype=np.int8)
    row[0] = np.int8(aid)
    row[1] = np.int8(kind)
    row[2] = np.int8(source)
    row[3] = np.int8(primary_face)
    row[4] = np.int8(primary_red)
    row[5] = np.int8(from_draw)
    row[6] = np.int8(declare_riichi)
    row[7] = np.int8(rem0)
    row[8] = np.int8(rem1)
    row[9] = np.int8(rem2)
    row[10] = np.int8(rem3)
    row[11] = np.int8(primary_red if rem0 >= 0 else 0)
    row[12] = np.int8(0)
    row[13] = np.int8(0)
    row[14] = np.int8(0)
    row[15] = np.int8(claim_intent)
    return row


def _build_action_desc_for_state_face(
    aid: int,
    *,
    target_face: int,
    target_red: int = 0,
    is_kakan: bool = False,
) -> np.ndarray:
    """Build an exact MahCu v7.1+ 16-byte descriptor for legal action `aid` in `0..124`."""
    if 0 <= aid <= 33:
        return _make_desc_row(aid, _KIND_DISCARD, primary_face=aid, rem0=aid)
    if 34 <= aid <= 36:
        f = RED5_FACES[aid - 34]
        return _make_desc_row(aid, _KIND_DISCARD, primary_face=f, primary_red=1, rem0=f)
    if 37 <= aid <= 70:
        f = aid - 37
        if is_kakan:
            return _make_desc_row(
                aid,
                _KIND_KAKAN,
                primary_face=f,
                primary_red=1 if (f in RED5_FACES and target_red) else 0,
                rem0=f,
            )
        # Ankan strictly sets primary_face == -1 in mahcu/include/mahcu/token_wire.hpp
        return _make_desc_row(
            aid,
            _KIND_ANKAN,
            primary_face=-1,
            primary_red=0,
            rem0=f,
            rem1=f,
            rem2=f,
            rem3=f,
        )
    if aid == 71:
        return _make_desc_row(
            aid,
            _KIND_TSUMOGIRI,
            primary_face=target_face,
            primary_red=target_red,
            from_draw=1,
            rem0=target_face,
        )
    if aid == 73:
        return _make_desc_row(aid, _KIND_TSUMO, primary_face=target_face, primary_red=target_red)
    if aid == 74:
        return _make_desc_row(
            aid,
            _KIND_RON,
            primary_face=target_face,
            primary_red=target_red,
            source=1,
            claim_intent=1,
        )
    if aid == 75:
        return _make_desc_row(
            aid,
            _KIND_PON,
            primary_face=target_face,
            source=2,
            rem0=target_face,
            rem1=target_face,
            claim_intent=1,
        )
    if aid == 76:
        return _make_desc_row(
            aid,
            _KIND_PON,
            primary_face=target_face,
            primary_red=0,
            source=2,
            rem0=target_face,
            rem1=target_face,
            claim_intent=1,
        )
    if aid == 77:
        return _make_desc_row(
            aid,
            _KIND_DAIMINKAN,
            primary_face=target_face,
            source=2,
            rem0=target_face,
            rem1=target_face,
            rem2=target_face,
            claim_intent=1,
        )
    if 78 <= aid <= 83:
        chi_slot = (aid - 78) // 2
        if chi_slot == 0:
            r0, r1 = target_face + 1, target_face + 2
        elif chi_slot == 1:
            r0, r1 = target_face - 1, target_face + 1
        else:
            r0, r1 = target_face - 2, target_face - 1
        r0 = int(np.clip(r0, 0, 26))
        r1 = int(np.clip(r1, 0, 26))
        return _make_desc_row(
            aid,
            _KIND_CHI,
            primary_face=target_face,
            source=3,
            rem0=r0,
            rem1=r1,
            claim_intent=1,
        )
    if aid == 84:
        return _make_desc_row(aid, _KIND_PASS, primary_face=-1)
    if aid == 85:
        return _make_desc_row(aid, _KIND_KYUUSHU, primary_face=-1)
    if 87 <= aid <= 120:
        f = aid - 87
        return _make_desc_row(
            aid,
            _KIND_RIICHI_DISCARD,
            primary_face=f,
            primary_red=0,
            declare_riichi=1,
            rem0=f,
        )
    if 121 <= aid <= 123:
        f = RED5_FACES[aid - 121]
        return _make_desc_row(
            aid,
            _KIND_RIICHI_DISCARD,
            primary_face=f,
            primary_red=1,
            declare_riichi=1,
            rem0=f,
        )
    if aid == 124:
        return _make_desc_row(
            aid,
            _KIND_RIICHI_DISCARD,
            primary_face=target_face,
            primary_red=target_red,
            from_draw=1,
            declare_riichi=1,
            rem0=target_face,
        )
    raise ValueError(f"Unexpected legal action id: {aid}")


def _make_rich_desc_batch(
    rng: np.random.Generator, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build `[B, 32, 16]` i8 candidate descriptors covering all MahCu action families."""
    desc_bk = np.full((batch_size, 32, 16), -1, dtype=np.int8)
    legal_counts = np.zeros((batch_size,), dtype=np.int32)
    for b in range(batch_size):
        f_suit = int(rng.integers(0, 27))
        f_red = RED5_FACES[b % 3]
        f_hon = 27 + (b % 7)
        cands = [
            _build_action_desc_for_state_face(f_suit, target_face=f_suit),
            _build_action_desc_for_state_face(34 + (b % 3), target_face=f_red),
            _build_action_desc_for_state_face(37 + f_suit, target_face=f_suit, is_kakan=False),
            _build_action_desc_for_state_face(37 + f_hon, target_face=f_hon, is_kakan=True),
            _build_action_desc_for_state_face(71, target_face=f_red, target_red=b % 2),
            _build_action_desc_for_state_face(75, target_face=f_suit),
            _build_action_desc_for_state_face(76, target_face=f_red),
            _build_action_desc_for_state_face(77, target_face=f_hon),
            _build_action_desc_for_state_face(78 + (b % 6), target_face=f_suit),
            _build_action_desc_for_state_face(87 + f_suit, target_face=f_suit),
            _build_action_desc_for_state_face(121 + (b % 3), target_face=f_red),
            _build_action_desc_for_state_face(124, target_face=f_red, target_red=(b + 1) % 2),
            _build_action_desc_for_state_face(73, target_face=f_suit),
            _build_action_desc_for_state_face(74, target_face=f_suit),
            _build_action_desc_for_state_face(84, target_face=f_suit),
            _build_action_desc_for_state_face(85, target_face=f_suit),
        ]
        lc = 4 + (b % (len(cands) - 3))
        legal_counts[b] = lc
        for k in range(lc):
            desc_bk[b, k] = cands[k]
    return desc_bk, legal_counts


__all__ = [
    "CAND_FEAT_COLS_V73",
    "PUBLIC_WIRE_WIDTH",
    "READOUT_GLOB_SLOTS",
    "READOUT_MODE_EDIT",
    "READOUT_MODE_PER_TILE",
    "RED5_FACES",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "_KIND_ANKAN",
    "_KIND_CHI",
    "_KIND_DAIMINKAN",
    "_KIND_DISCARD",
    "_KIND_KAKAN",
    "_KIND_KYUUSHU",
    "_KIND_PASS",
    "_KIND_PON",
    "_KIND_RIICHI_DISCARD",
    "_KIND_RON",
    "_KIND_TSUMO",
    "_KIND_TSUMOGIRI",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "_build_action_desc_for_state_face",
    "_load_module_from_path",
    "_make_desc_row",
    "_make_rich_desc_batch",
    "annotations",
    "compute_canary_logit_hash",
    "desc_bk_to_readout_idx",
    "eval_infer_params_to_dict",
    "expected_param_specs",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_privq_from_actor",
    "jax",
    "jnp",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "muon_slice_map",
    "np",
    "os",
    "pack_eval_infer_params",
    "pack_games_3_3d",
    "per_tile_readout_forward",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_tok_ext",
    "permute_tok_pub",
    "save_safetensors_params",
    "st_safe_open",
    "sys",
    "tarfile",
    "tempfile",
    "time",
    "unpack_games_3_3d",
]
