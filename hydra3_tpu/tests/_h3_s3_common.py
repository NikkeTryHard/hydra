from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    build_edge_type_39x39,
)
from hydra3_tpu.model import _decode_chi_geom_onehot
from hydra3_tpu.rl_loss import unpack_b2_bits
from hydra3_tpu.s3_symmetry import (
    GREEN_COL_IDX,
    GREEN_FACES,
    MELD_KIND_COLS,
    MELD_SUIT_COLS,
    S3_ACTION_ID_LUT,
    S3_COMPOSE,
    S3_DESC_FACE_LUT,
    S3_GREEN_MASK_34,
    S3_INV_PERM_IDS,
    S3_INV_PERMS,
    S3_MELD_SUIT_IDX_LUT,
    S3_MELD_SUIT_LUT,
    S3_NUM_PERMS,
    S3_PERMS,
    S3_TILE37_GATHER,
    S3_TILE37_LUT,
    S3_TOKEN39_GATHER,
    SUIT_DISC_COL_START,
    compose_perm_id,
    invert_perm_id,
    permute_b1_cd1,
    permute_b2_mask_u32,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_privq_batch,
    permute_tok_ext,
    permute_tok_pub,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")

__all__ = [
    "CAND_FEAT_COLS_V73",
    "GREEN_COL_IDX",
    "GREEN_FACES",
    "LEGACY_V5_PUBLIC_WIRE_WIDTH",
    "MAX_EVENTS_V72",
    "MAX_EVENTS_V73",
    "MELD_KIND_COLS",
    "MELD_SUIT_COLS",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "S3_ACTION_ID_LUT",
    "S3_COMPOSE",
    "S3_DESC_FACE_LUT",
    "S3_GREEN_MASK_34",
    "S3_INV_PERMS",
    "S3_INV_PERM_IDS",
    "S3_MELD_SUIT_IDX_LUT",
    "S3_MELD_SUIT_LUT",
    "S3_NUM_PERMS",
    "S3_PERMS",
    "S3_TILE37_GATHER",
    "S3_TILE37_LUT",
    "S3_TOKEN39_GATHER",
    "SEQ_LEN",
    "SUIT_DISC_COL_START",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V73",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "_decode_chi_geom_onehot",
    "build_edge_type_39x39",
    "compose_perm_id",
    "importlib",
    "invert_perm_id",
    "jax",
    "jnp",
    "np",
    "os",
    "permute_b1_cd1",
    "permute_b2_mask_u32",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_priv_extra",
    "permute_privq_batch",
    "permute_tok_ext",
    "permute_tok_pub",
    "sys",
    "unpack_b2_bits",
]
