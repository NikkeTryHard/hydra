from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MULTI_UTILITY_PROFILES,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    parse_multi_utility_mix,
    payoff_vector,
)
from hydra3_tpu.eval_tpu import _flat_total_words, evaluate_h2h_tpu
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import (
    _b1_sinkhorn_fwd_impl,
    b1_cd1_fused_kl_loss,
    forward_model,
    reprice_q_rank4_st,
)
from hydra3_tpu.optim import (
    _cautious_adamw_tensor,
    _ns_wide,
    generation_schedule,
    init_opt_state,
    is_simbav2_row_unit,
    optimizer_step,
    param_allows_wd,
    resolve_opt_mode,
)
from hydra3_tpu.rl_loss import (
    H3GrpOracle,
    actor_minibatch_loss,
    apply_crn_group_loo,
    compute_semimdp_gae,
    estimate_opp_cv_cstar,
    privq_minibatch_loss,
    privq_tv_loss,
    solve_vr2_ridge_by_profile,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    opt_state_to_numpy,
    params_to_numpy_f32,
    save_opt_state_safetensors,
    save_safetensors_numpy,
    save_safetensors_params,
)
from hydra3_tpu.tpu_buffers import (
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    TerminalVerifiedRing,
    solve_vr2_ridge_corr,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    StepOutcome,
    _build_batched_vgrp_rp,
    _flat_raw_k_split_bounds,
    make_initial_train_state,
)
from jax import export as jax_export
from jax._src import mesh as jax_mesh

__all__ = [
    "MULTI_UTILITY_PROFILES",
    "PUBLIC_WIRE_WIDTH",
    "ContiguousCriticReplayRing",
    "CriticReplayGroup",
    "H3GrpOracle",
    "Hydra3TpuTrainer",
    "Path",
    "StepOutcome",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_b1_sinkhorn_fwd_impl",
    "_build_batched_vgrp_rp",
    "_cautious_adamw_tensor",
    "_flat_raw_k_split_bounds",
    "_flat_total_words",
    "_ns_wide",
    "actor_minibatch_loss",
    "apply_crn_group_loo",
    "b1_cd1_fused_kl_loss",
    "compute_canary_logit_hash",
    "compute_semimdp_gae",
    "estimate_opp_cv_cstar",
    "evaluate_h2h_tpu",
    "forward_model",
    "generation_schedule",
    "init_model_params",
    "init_opt_state",
    "is_simbav2_row_unit",
    "jax",
    "jax_export",
    "jax_mesh",
    "jnp",
    "json",
    "load_opt_state_safetensors",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_initial_train_state",
    "make_kernel_ops",
    "math",
    "np",
    "opt_state_to_numpy",
    "optimizer_step",
    "os",
    "param_allows_wd",
    "params_to_numpy_f32",
    "parse_multi_utility_mix",
    "payoff_vector",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "reprice_q_rank4_st",
    "resolve_opt_mode",
    "save_opt_state_safetensors",
    "save_safetensors_numpy",
    "save_safetensors_params",
    "solve_vr2_ridge_by_profile",
    "solve_vr2_ridge_corr",
    "sys",
    "tempfile",
    "time",
]
