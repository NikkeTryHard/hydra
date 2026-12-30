from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MULTI_UTILITY_PROFILES,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    VR2_AIVAT_CHANNELS,
    VR2_RIDGE_DIM,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.model import reprice_q4_rel_from_rank4, reprice_q_rank4_st
from hydra3_tpu.rl_loss import (
    actor_minibatch_loss,
    compute_vr2_trace_and_gram,
    privq_minibatch_loss,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import Vr2AivatEstimator, solve_vr2_ridge_corr
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state

train_tpu_v72 = importlib.import_module("train_tpu_v72")

__all__ = [
    "MULTI_UTILITY_PROFILES",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "VR2_AIVAT_CHANNELS",
    "VR2_RIDGE_DIM",
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "Vr2AivatEstimator",
    "actor_minibatch_loss",
    "compute_vr2_trace_and_gram",
    "init_model_params",
    "jax",
    "jnp",
    "json",
    "make_initial_train_state",
    "np",
    "os",
    "payoff_vector",
    "privq_minibatch_loss",
    "reprice_q4_rel_from_rank4",
    "reprice_q_rank4_st",
    "solve_vr2_ridge_corr",
    "sys",
    "train_tpu_v72",
]
