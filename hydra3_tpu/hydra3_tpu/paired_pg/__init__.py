"""Distinct-Action Paired Placement Policy Gradient (Deep Report #6 §§18.1-18.4, Breakthrough #9).

100% self-contained inside `hydra3_tpu` (zero imports from `hydra3_v8`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..config import V72ModelConfig, wire_has_cand_feat, wire_has_tok_ext
from ..model import ParamsDict, forward_model
from ..rl_loss import sample_gumbel_actions_dense_bk
from .rollout import (
    PairedContinuationResult,
    _run_fork_continuations_tpu,
    make_rollout_step_fn,
    map_local_to_ext_actions,
    rollout_paired_continuations_tpu,
    rollout_single_continuations_tpu,
)
from .surrogate import (
    _U_AVOID4_F64,
    _U_FIRST_F64,
    _U_TOP2_F64,
    PL120_AVOID4_WEIGHT,
    PL120_FIRST_WEIGHT,
    PL120_TOP2_WEIGHT,
    PLACEMENT_COMPONENTS,
    U_AVOID4,
    U_FIRST,
    U_TOP2,
    U_TOTAL,
    _sample_categorical_rows_f64,
    _validate_ranks_i32,
    masked_log_softmax_bk,
    paired_pg_component_grads,
    paired_pg_surrogate_loss,
    placement_contrast_components,
    placement_utility_components,
    sample_distinct_action_pair_np,
    sample_paired_gumbel_actions_dense_bk,
    single_rollout_component_grads,
    single_rollout_pg_surrogate_loss,
)

__all__ = [
    "PL120_AVOID4_WEIGHT",
    "PL120_FIRST_WEIGHT",
    "PL120_TOP2_WEIGHT",
    "PLACEMENT_COMPONENTS",
    "U_AVOID4",
    "U_FIRST",
    "U_TOP2",
    "U_TOTAL",
    "_U_AVOID4_F64",
    "_U_FIRST_F64",
    "_U_TOP2_F64",
    "Any",
    "Callable",
    "Mapping",
    "PairedContinuationResult",
    "ParamsDict",
    "V72ModelConfig",
    "_run_fork_continuations_tpu",
    "_sample_categorical_rows_f64",
    "_validate_ranks_i32",
    "dataclass",
    "forward_model",
    "jax",
    "jnp",
    "make_rollout_step_fn",
    "map_local_to_ext_actions",
    "masked_log_softmax_bk",
    "np",
    "paired_pg_component_grads",
    "paired_pg_surrogate_loss",
    "placement_contrast_components",
    "placement_utility_components",
    "rollout_paired_continuations_tpu",
    "rollout_single_continuations_tpu",
    "sample_distinct_action_pair_np",
    "sample_gumbel_actions_dense_bk",
    "sample_paired_gumbel_actions_dense_bk",
    "single_rollout_component_grads",
    "single_rollout_pg_surrogate_loss",
    "wire_has_cand_feat",
    "wire_has_tok_ext",
]
