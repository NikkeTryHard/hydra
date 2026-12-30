"""Evaluation subpackage: slim parameter packing, JIT rollout steps, and H2H runner."""

from __future__ import annotations

import inspect
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    V72ModelConfig,
    default_max_events_for_wire,
    supports_vertical_vmem_backbone,
    wire_has_tok_ext,
)
from ..model import ParamsDict, forward_model
from ..safetensors_io import (
    BOARDMIX_BASE_KEYS,
    CAND_DIRECT_KEY,
    ensure_v73_wire_params,
)
from .h2h_runner import evaluate_h2h_tpu, warmup_eval_jits
from .infer_jit import (
    _get_dual_greedy_step_flat_u32_fn,
    _get_dual_greedy_step_full_fn,
    _get_dual_greedy_step_part_fn,
    _get_dual_greedy_step_part_packed_fn,
)
from .stats_ci import (
    _PL120_U,
    _PT7D_U,
    _PT9D_REL_U,
    _PT9D_U,
    _t_crit_95,
)
from .weight_pack import (
    _BOARDMIX_BASE_KEYS,
    _EVAL_JIT_CACHE,
    _EVAL_WARMED_KEYS,
    _EVENT_GRU_KEYS,
    _NON_BACKBONE_PREFIXES,
    _PACK_EVAL_INFER_CACHE,
    _PACK_WEIGHTS_CACHE,
    _TRAIN_ONLY_AUX_DROP_KEYS,
    _TRAIN_ONLY_AUX_DROP_PREFIXES,
    EvalInferParams,
    _call_slices_fn,
    _flat_slice_max_events,
    _flat_slice_span,
    _flat_slice_start,
    _flat_slices_cache_key,
    _flat_total_words,
    _get_flat_part_slices_fn,
    _get_pack_eval_infer_fn,
    _get_pack_weights_fn,
    _rkops_cache_key,
    _select_greedy_with_opt_agari_cert,
    _supports_compute_aivat,
    _supports_skip_compact,
    _try_import_mext,
    compact_partition_sizes,
    compact_tail_partition_sizes,
    eval_infer_params_to_dict,
    pack_eval_infer_params,
    strip_train_only_aux_params,
    unpack_flat_part_u32,
    unpack_flat_part_v73_u32,
)

run_v72_h2h_eval_tpu = evaluate_h2h_tpu

__all__ = [
    "BOARDMIX_BASE_KEYS",
    "CAND_DIRECT_KEY",
    "CAND_FEAT_COLS_V73",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V72",
    "_BOARDMIX_BASE_KEYS",
    "_EVAL_JIT_CACHE",
    "_EVAL_WARMED_KEYS",
    "_EVENT_GRU_KEYS",
    "_NON_BACKBONE_PREFIXES",
    "_PACK_EVAL_INFER_CACHE",
    "_PACK_WEIGHTS_CACHE",
    "_PL120_U",
    "_PT7D_U",
    "_PT9D_REL_U",
    "_PT9D_U",
    "_TRAIN_ONLY_AUX_DROP_KEYS",
    "_TRAIN_ONLY_AUX_DROP_PREFIXES",
    "Any",
    "EvalInferParams",
    "NamedTuple",
    "ParamsDict",
    "ThreadPoolExecutor",
    "V72ModelConfig",
    "_call_slices_fn",
    "_flat_slice_max_events",
    "_flat_slice_span",
    "_flat_slice_start",
    "_flat_slices_cache_key",
    "_flat_total_words",
    "_get_dual_greedy_step_flat_u32_fn",
    "_get_dual_greedy_step_full_fn",
    "_get_dual_greedy_step_part_fn",
    "_get_dual_greedy_step_part_packed_fn",
    "_get_flat_part_slices_fn",
    "_get_pack_eval_infer_fn",
    "_get_pack_weights_fn",
    "_rkops_cache_key",
    "_select_greedy_with_opt_agari_cert",
    "_supports_compute_aivat",
    "_supports_skip_compact",
    "_t_crit_95",
    "_try_import_mext",
    "compact_partition_sizes",
    "compact_tail_partition_sizes",
    "default_max_events_for_wire",
    "ensure_v73_wire_params",
    "eval_infer_params_to_dict",
    "evaluate_h2h_tpu",
    "forward_model",
    "inspect",
    "jax",
    "jnp",
    "lax",
    "math",
    "np",
    "pack_eval_infer_params",
    "replace",
    "run_v72_h2h_eval_tpu",
    "strip_train_only_aux_params",
    "supports_vertical_vmem_backbone",
    "time",
    "unpack_flat_part_u32",
    "unpack_flat_part_v73_u32",
    "warmup_eval_jits",
    "wire_has_tok_ext",
]
