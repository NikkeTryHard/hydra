from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.single_interv import (
    CAT_CALL_PASS,
    CAT_KAN_DECLINE,
    CAT_NONE,
    CAT_PUSH_RETREAT,
    CAT_RIICHI_DAMA,
    GATE_G0,
    GATE_G1,
    GATE_OUT,
    RBGateSurrogateOut,
    SingleIntervConfig,
    TableExplorationState,
    _masked_lse_diff,
    begin_rollout_segment,
    compute_balanced_gate_delta_hat,
    compute_rb_gate_surrogate,
    compute_segment_weights_and_rb_psi,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    reset_completed_tables,
    sample_single_intervention_dense_bk,
)

from hydra3_v8 import rl_report5_single_interv as v8_si

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

_SINGLE_INTERV_DIR = _TPU_PKG_ROOT / "hydra3_tpu" / "single_interv"

__all__ = [
    "CAT_CALL_PASS",
    "CAT_KAN_DECLINE",
    "CAT_NONE",
    "CAT_PUSH_RETREAT",
    "CAT_RIICHI_DAMA",
    "GATE_G0",
    "GATE_G1",
    "GATE_OUT",
    "_REPO_ROOT",
    "_SINGLE_INTERV_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "RBGateSurrogateOut",
    "SingleIntervConfig",
    "TableExplorationState",
    "_masked_lse_diff",
    "ast",
    "begin_rollout_segment",
    "compute_balanced_gate_delta_hat",
    "compute_rb_gate_surrogate",
    "compute_segment_weights_and_rb_psi",
    "detect_semantic_gates_dense_bk",
    "init_table_exploration_state",
    "jax",
    "jnp",
    "json",
    "math",
    "np",
    "os",
    "re",
    "reset_completed_tables",
    "sample_single_intervention_dense_bk",
    "sys",
    "tempfile",
    "v8_si",
]
