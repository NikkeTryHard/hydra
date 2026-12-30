from __future__ import annotations

# ruff: noqa: E402
import json
import math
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


_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"


for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import eval_search_tpu  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MAX_EVENTS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
)
from hydra3_tpu.eval_tpu import pack_eval_infer_params
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.search_opd_tpu import (
    DESC_COL_DECLARE_RIICHI,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_ANKAN,
    KIND_CHI,
    KIND_DISCARD,
    KIND_PASS,
    KIND_RIICHI_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    KIND_TSUMOGIRI,
    MAX_ACTIONS_BK,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_LIVE_WALL,
    TOK_MATCH_COL_LIVE_WALL_LT4,
    TOK_MATCH_COL_OORASU,
    TOK_MATCH_COL_OPP_RIICHI_ANY,
    TOK_MATCH_COL_ROUND_IDX2,
    TOK_MATCH_COL_ROUND_IDX3,
    TOK_MATCH_COL_ROUND_SOUTH,
    TOK_MATCH_COL_SOUTH_PLUS,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_SEAT_COL_RIICHI,
    _masked_log_softmax_probs,
    _merge_twin_logits,
    _pairwise_discard_twins,
    compute_ess_bayes_weights,
    compute_hard_turn_mask,
    compute_purified_search_target,
    extract_public_turn_flags,
    make_stage1_privq_broadcast_fn,
    opd_override_calibration_slope,
    opd_skew_kl_loss,
    select_stage2_escalation,
)


def _base_turn_batch(bsz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits = np.zeros((bsz, MAX_ACTIONS_BK), dtype=np.float32)
    logits[:, 0] = 3.0
    logits[:, 1:] = 0.0
    lc = np.full((bsz,), 4, dtype=np.int32)
    desc = np.zeros((bsz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    tok = np.zeros((bsz, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    return logits, lc, desc, tok


__all__ = [
    "DESC_COL_DECLARE_RIICHI",
    "DESC_COL_KIND",
    "DESC_COL_PRIMARY_FACE",
    "KIND_ANKAN",
    "KIND_CHI",
    "KIND_DISCARD",
    "KIND_PASS",
    "KIND_RIICHI_DISCARD",
    "KIND_RON",
    "KIND_TSUMO",
    "KIND_TSUMOGIRI",
    "MAX_ACTIONS_BK",
    "MAX_EVENTS",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "TOK_HERO_SEAT_ROW",
    "TOK_MATCH_COL_CERT_BOTTOM",
    "TOK_MATCH_COL_IS_HAITEI",
    "TOK_MATCH_COL_LIVE_WALL",
    "TOK_MATCH_COL_LIVE_WALL_LT4",
    "TOK_MATCH_COL_OORASU",
    "TOK_MATCH_COL_OPP_RIICHI_ANY",
    "TOK_MATCH_COL_ROUND_IDX2",
    "TOK_MATCH_COL_ROUND_IDX3",
    "TOK_MATCH_COL_ROUND_SOUTH",
    "TOK_MATCH_COL_SOUTH_PLUS",
    "TOK_MATCH_COL_STILL_4TH_ENDS",
    "TOK_MATCH_ROW",
    "TOK_SEAT_COL_RIICHI",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_TPU_SCRIPTS_DIR",
    "Any",
    "Path",
    "V72ModelConfig",
    "_base_turn_batch",
    "_masked_log_softmax_probs",
    "_merge_twin_logits",
    "_p",
    "_pairwise_discard_twins",
    "compute_ess_bayes_weights",
    "compute_hard_turn_mask",
    "compute_purified_search_target",
    "eval_search_tpu",
    "extract_public_turn_flags",
    "forward_model",
    "init_model_params",
    "jax",
    "jnp",
    "json",
    "make_stage1_privq_broadcast_fn",
    "math",
    "np",
    "opd_override_calibration_slope",
    "opd_skew_kl_loss",
    "os",
    "pack_eval_infer_params",
    "select_stage2_escalation",
    "sys",
    "tempfile",
]
