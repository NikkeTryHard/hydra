from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    attnres_source_slots,
    build_edge_type_39x39,
)
from hydra3_tpu.kernels.attn_s39_packed import unpack_games_3_3d
from hydra3_tpu.kernels.backbone_vert_train import (
    StackedBackboneStage01Weights,
    backbone_vert_train,
    backbone_vert_train_prestacked,
    backbone_vert_train_prestacked_sb,
    make_backbone_vert_train_op,
    stack_backbone_weights_stage01,
    unstack_backbone_dweights_stage01,
)
from hydra3_tpu.kernels.rollout_mega_6l import (
    StackedRolloutWeights,
    make_rollout_mega_6l_op,
    rollout_mega_6l_prestacked,
    rollout_mega_6l_prestacked_sb,
)
from hydra3_tpu.kernels.stem_pack_3g_vmem import stem_pack_3g_vmem
from hydra3_tpu.model import (
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _rmsnorm_bf16,
    belief_heads_forward,
    belief_heads_forward_sb,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import lax
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir, passmanager
from jax.experimental.mosaic.dialects import tpu as mosaic_tpu

_REPO_TPU_ROOT = str(Path(__file__).resolve().parents[1])

__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_REPO_TPU_ROOT",
    "Any",
    "Path",
    "StackedBackboneStage01Weights",
    "StackedRolloutWeights",
    "V72ModelConfig",
    "_bf16",
    "_block_attnres",
    "_f32",
    "_gemm_bf16",
    "_gemm_bf16_to_f32",
    "_rmsnorm_bf16",
    "attnres_source_slots",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "backbone_vert_train_prestacked_sb",
    "base64",
    "belief_heads_forward",
    "belief_heads_forward_sb",
    "build_edge_type_39x39",
    "init_model_params",
    "ir",
    "jax",
    "jax_mlir",
    "jnp",
    "json",
    "lax",
    "make_backbone_vert_train_op",
    "make_rollout_mega_6l_op",
    "mosaic_tpu",
    "np",
    "os",
    "passmanager",
    "rollout_mega_6l_prestacked",
    "rollout_mega_6l_prestacked_sb",
    "stack_backbone_weights_stage01",
    "stem_pack_3g_vmem",
    "sys",
    "time",
    "unpack_games_3_3d",
    "unstack_backbone_dweights_stage01",
]
