"""Path C1 3M-param InfoNCE World-Plausibility Rescorer package."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from ..config import (
    SEQ_LEN,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    default_max_events_for_wire,
)
from ..model import _bf16, _f32, _gemm_bf16, _gemm_bf16_to_f32, _rmsnorm_bf16
from ..safetensors_io import (
    ParamsDict,
    count_params,
    get_git_sha,
    load_safetensors_metadata,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from .config import (
    _TERM_HONOR_IDX,
    NUM_OPP_SEATS,
    RESCORER_VERSION,
    WORLD_FEAT_DIM,
    InfoNCERescorerConfig,
    expected_infonce_rescorer_specs,
    infonce_param_allows_wd,
    init_infonce_rescorer_params,
)
from .scoring import (
    _apply_dropout,
    _build_world_seat_features,
    _encode_public_context,
    _sdpa_bf16,
    _sdpa_bf16_bwd,
    _sdpa_bf16_fwd,
    _unpack_world_physics_u32,
    detect_duplicate_negatives,
    score_worlds,
)
from .training import (
    InfoNCEOptState,
    _parse_bool_meta,
    infonce_loss_and_metrics,
    infonce_train_step,
    init_infonce_opt_state,
    load_infonce_rescorer,
    save_infonce_rescorer,
)

__all__ = [
    "NUM_OPP_SEATS",
    "RESCORER_VERSION",
    "SEQ_LEN",
    "WIRE_VERSION_V8",
    "WIRE_VERSION_V72",
    "WIRE_VERSION_V73",
    "WORLD_FEAT_DIM",
    "_TERM_HONOR_IDX",
    "InfoNCEOptState",
    "InfoNCERescorerConfig",
    "NamedTuple",
    "ParamsDict",
    "Path",
    "_apply_dropout",
    "_bf16",
    "_build_world_seat_features",
    "_encode_public_context",
    "_f32",
    "_gemm_bf16",
    "_gemm_bf16_to_f32",
    "_parse_bool_meta",
    "_rmsnorm_bf16",
    "_sdpa_bf16",
    "_sdpa_bf16_bwd",
    "_sdpa_bf16_fwd",
    "_unpack_world_physics_u32",
    "count_params",
    "dataclass",
    "default_max_events_for_wire",
    "detect_duplicate_negatives",
    "expected_infonce_rescorer_specs",
    "get_git_sha",
    "infonce_loss_and_metrics",
    "infonce_param_allows_wd",
    "infonce_train_step",
    "init_infonce_opt_state",
    "init_infonce_rescorer_params",
    "jax",
    "jnp",
    "load_infonce_rescorer",
    "load_safetensors_metadata",
    "math",
    "np",
    "params_to_numpy_f32",
    "partial",
    "save_infonce_rescorer",
    "save_safetensors_numpy",
    "score_worlds",
    "st_load_numpy",
]
