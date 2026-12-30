from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    attnres_source_slots,
    build_edge_type_39x39,
    payoff_vector,
)
from hydra3_tpu.model import (
    _b1_sinkhorn_fwd_impl,
    b1_cd1_fused_kl_loss,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    forward_model,
)
from hydra3_tpu.optim import (
    _cautious_adamw_tensor,
    generation_schedule,
    init_opt_state,
    optimizer_step,
    param_allows_wd,
)
from hydra3_tpu.rl_loss import (
    actor_minibatch_loss,
    compute_semimdp_gae,
    sample_gumbel_actions_dense_bk,
    segment_log_softmax,
)
from hydra3_tpu.safetensors_io import (
    count_params,
    init_model_params,
    load_safetensors_params,
    muon_slice_map,
)

__all__ = [
    "PRIV_WIRE_WIDTH",
    "PUBLIC_WIRE_WIDTH",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_b1_sinkhorn_fwd_impl",
    "_cautious_adamw_tensor",
    "actor_minibatch_loss",
    "attnres_source_slots",
    "b1_cd1_fused_kl_loss",
    "build_edge_type_39x39",
    "compute_semimdp_gae",
    "count_params",
    "edit_scorer_chosen_forward",
    "edit_scorer_forward",
    "forward_model",
    "generation_schedule",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "load_safetensors_params",
    "muon_slice_map",
    "np",
    "optimizer_step",
    "os",
    "param_allows_wd",
    "payoff_vector",
    "sample_gumbel_actions_dense_bk",
    "segment_log_softmax",
]
