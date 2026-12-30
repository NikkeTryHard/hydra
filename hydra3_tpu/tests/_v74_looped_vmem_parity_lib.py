from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    attnres_source_slots,
    attnres_stage_base_slots,
    build_edge_type_39x39_directed,
    infer_model_cfg_from_ckpt,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.kernels.attn_s39_packed import pack_games_3_3d, unpack_games_3_3d
from hydra3_tpu.kernels.backbone_vert_train import (
    StackedBackboneStage01Weights,
    backbone_vert_train,
    backbone_vert_train_prestacked,
    backbone_vert_train_prestacked_sb,
    make_backbone_vert_train_op,
    stack_backbone_weights_stage01,
    unstack_backbone_dweights_stage01,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.kernels.rollout_mega_6l import (
    StackedRolloutWeights,
    make_rollout_mega_6l_op,
    pack_rollout_weights,
    rollout_mega_6l_prestacked,
    rollout_mega_6l_prestacked_sb,
)
from hydra3_tpu.model import (
    ParamsDict,
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _rmsnorm_bf16,
    backbone_forward,
    forward_model,
)
from hydra3_tpu.optim import init_opt_state, optimizer_step, param_allows_wd
from hydra3_tpu.rl_loss import actor_minibatch_loss
from hydra3_tpu.s3_symmetry import (
    S3_NUM_PERMS,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_tok_ext,
    permute_tok_pub,
    project_s3_equiv_params,
)
from hydra3_tpu.safetensors_io import (
    CAND_DIRECT_KEY,
    count_params,
    expected_param_specs,
    init_model_params,
    init_privq_from_actor,
)
from hydra3_tpu.trainer import _backbone_s01_keys
from jax import export, lax

__all__ = [
    "CAND_DIRECT_KEY",
    "CAND_FEAT_COLS_V73",
    "MAX_EVENTS_V73",
    "PUBLIC_WIRE_WIDTH",
    "S3_NUM_PERMS",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V73",
    "Any",
    "ParamsDict",
    "Path",
    "StackedBackboneStage01Weights",
    "StackedRolloutWeights",
    "V72ModelConfig",
    "V72RlConfig",
    "_backbone_s01_keys",
    "_bf16",
    "_block_attnres",
    "_f32",
    "_gemm_bf16",
    "_gemm_bf16_to_f32",
    "_rmsnorm_bf16",
    "actor_minibatch_loss",
    "attnres_source_slots",
    "attnres_stage_base_slots",
    "backbone_forward",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "backbone_vert_train_prestacked_sb",
    "build_edge_type_39x39_directed",
    "count_params",
    "expected_param_specs",
    "export",
    "forward_model",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "init_privq_from_actor",
    "jax",
    "jnp",
    "lax",
    "make_backbone_vert_train_op",
    "make_kernel_ops",
    "make_rollout_mega_6l_op",
    "math",
    "np",
    "optimizer_step",
    "os",
    "pack_games_3_3d",
    "pack_rollout_weights",
    "param_allows_wd",
    "payoff_vector",
    "permute_b1_cd1",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_tok_ext",
    "permute_tok_pub",
    "project_s3_equiv_params",
    "replace",
    "rollout_mega_6l_prestacked",
    "rollout_mega_6l_prestacked_sb",
    "stack_backbone_weights_stage01",
    "supports_vertical_vmem_backbone",
    "sys",
    "time",
    "unpack_games_3_3d",
    "unstack_backbone_dweights_stage01",
]
