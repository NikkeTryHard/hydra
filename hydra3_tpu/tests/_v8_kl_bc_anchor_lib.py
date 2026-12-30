from __future__ import annotations

import contextlib
import importlib.util
import itertools
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.optim import generation_schedule, init_opt_state, param_allows_wd, update_ema
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_semimdp_gae
from hydra3_tpu.safetensors_io import (
    init_model_params,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _actor_minibatch_group_indices,
    _aggregate_actor_aux_host,
    _kl_ema_for_gen,
    _project_v4_constant_sum,
    _reset_opt_first_moments,
    make_initial_train_state,
)

__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "Any",
    "Hydra3TpuTrainer",
    "Iterator",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_actor_minibatch_group_indices",
    "_aggregate_actor_aux_host",
    "_kl_ema_for_gen",
    "_project_v4_constant_sum",
    "_reset_opt_first_moments",
    "actor_minibatch_loss",
    "compute_semimdp_gae",
    "contextlib",
    "generation_schedule",
    "importlib",
    "init_model_params",
    "init_opt_state",
    "itertools",
    "jax",
    "jnp",
    "load_safetensors_params",
    "make_initial_train_state",
    "math",
    "np",
    "os",
    "param_allows_wd",
    "params_to_numpy_f32",
    "re",
    "save_safetensors_numpy",
    "sys",
    "tempfile",
    "update_ema",
]
